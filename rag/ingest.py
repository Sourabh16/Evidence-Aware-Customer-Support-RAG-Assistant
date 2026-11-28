"""Turn raw GitHub Docs markdown into clean plain-text articles.

GitHub Docs uses Liquid templating, so before the text is usable we:
  1. read the YAML front matter (title, intro, versions)
  2. replace {% data reusables.x.y %} / {% data variables.x.y %} with their real text
  3. evaluate {% ifversion %} blocks, keeping the GitHub.com (fpt / ghec) version
  4. strip the remaining tags and simplify markdown (links, notes, images)

Output: data/articles.jsonl with one {"id", "title", "url", "text"} record per line.
Run:    python -m rag.ingest
"""

import json
import re
from pathlib import Path

import yaml

from rag.config import ROOT, settings

DOCS_ROOT = ROOT / "data" / "raw" / "github-docs"
SECTIONS = ["authentication", "billing", "account-and-profile"]
BASE_URL = "https://docs.github.com/en"
MIN_WORDS = 50

DATA_TAG = re.compile(r"\{%-?\s*(?:data|indented_data_reference)\s+([\w.\-/]+)[^%]*-?%\}")
COND_TAG = re.compile(r"\{%-?\s*(ifversion|elsif|else|endif)\b(.*?)-?%\}", re.S)
ANY_TAG = re.compile(r"\{%.*?%\}|\{\{.*?\}\}", re.S)

_variables_cache: dict[str, dict] = {}


# ---------- Step 2: resolve {% data ... %} references ----------

def _lookup_data(ref: str) -> str:
    """Return the text for 'reusables.gpg.foo' or 'variables.product.github'."""
    parts = ref.split(".")
    if parts[0] == "reusables":
        path = DOCS_ROOT / "data" / "reusables" / Path(*parts[1:]).with_suffix(".md")
        return path.read_text(encoding="utf-8").strip() if path.exists() else ""
    if parts[0] == "variables" and len(parts) >= 3:
        file = parts[1]
        if file not in _variables_cache:
            path = DOCS_ROOT / "data" / "variables" / f"{file}.yml"
            _variables_cache[file] = yaml.safe_load(path.read_text()) if path.exists() else {}
        value = _variables_cache[file]
        for key in parts[2:]:
            value = value.get(key, "") if isinstance(value, dict) else ""
        return str(value).strip()
    return ""


def resolve_data(text: str, depth: int = 0) -> str:
    """Substitute data references; reusables can contain more references, so recurse."""
    if depth > 5 or "{%" not in text:
        return text
    new = DATA_TAG.sub(lambda m: _lookup_data(m.group(1)), text)
    return new if new == text else resolve_data(new, depth + 1)


# ---------- Step 3: evaluate {% ifversion %} blocks ----------

def _version_is_on(condition: str) -> bool:
    """We index the GitHub.com docs: fpt (Free/Pro/Team) and ghec are on, ghes is off.
    Feature-flag names (e.g. 'copilot') are treated as on."""
    condition = condition.strip()
    if not condition:
        return False
    for alternative in condition.split(" or "):
        if all(_atom(a) for a in alternative.split(" and ")):
            return True
    return False


def _atom(atom: str) -> bool:
    atom = atom.strip()
    if atom.startswith("not "):
        return not _atom(atom[4:])
    name = atom.split()[0] if atom else ""
    return not name.startswith("ghes")


def resolve_conditionals(text: str) -> str:
    out: list[str] = []
    # each frame: [parent_active, a_branch_already_taken, current_branch_active]
    stack: list[list[bool]] = []
    pos = 0

    def active() -> bool:
        return all(f[2] for f in stack)

    for m in COND_TAG.finditer(text):
        if active():
            out.append(text[pos:m.start()])
        pos = m.end()
        tag, cond = m.group(1), m.group(2)
        if tag == "ifversion":
            on = _version_is_on(cond)
            stack.append([active(), on, on])
        elif not stack:
            continue  # unmatched tag, ignore
        elif tag == "elsif":
            frame = stack[-1]
            on = not frame[1] and _version_is_on(cond)
            frame[2] = on
            frame[1] = frame[1] or on
        elif tag == "else":
            frame = stack[-1]
            frame[2] = not frame[1]
            frame[1] = True
        else:  # endif
            stack.pop()
    if active():
        out.append(text[pos:])
    return "".join(out)


# ---------- Step 4: markdown cleanup ----------

def _slug_to_title(path: str) -> str:
    slug = path.rstrip("/").split("/")[-1].split("#")[0]
    return slug.replace("-", " ").capitalize()


def clean_markdown(text: str) -> str:
    text = ANY_TAG.sub("", text)                                      # leftover tags
    text = re.sub(r"<!--.*?-->", "", text, flags=re.S)                # html comments
    text = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", text)                  # images
    text = re.sub(r"\[AUTOTITLE\]\(([^)]*)\)", lambda m: _slug_to_title(m.group(1)), text)
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)              # [text](url) -> text
    text = re.sub(r"^\s*>\s*\[!(\w+)\]\s*$", lambda m: m.group(1).capitalize() + ":", text, flags=re.M)
    text = re.sub(r"^(\s*)>\s?", r"\1", text, flags=re.M)             # blockquote markers
    text = re.sub(r"<[^>\n]+>", "", text)                             # inline html tags
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def render(text: str) -> str:
    return clean_markdown(resolve_conditionals(resolve_data(text)))


# ---------- Article loading ----------

def parse_article(path: Path) -> dict | None:
    raw = path.read_text(encoding="utf-8")
    if not raw.startswith("---"):
        return None
    _, front, body = raw.split("---", 2)
    meta = yaml.safe_load(front) or {}

    versions = meta.get("versions") or {}
    if not any(k in versions for k in ("fpt", "ghec", "feature")):
        return None  # GitHub Enterprise Server only article

    title = render(str(meta.get("title", ""))).strip()
    intro = render(str(meta.get("intro", ""))).strip()
    body = render(body)
    text = f"{title}\n\n{intro}\n\n{body}".strip()
    if len(text.split()) < MIN_WORDS:
        return None

    rel = path.relative_to(DOCS_ROOT / "content").with_suffix("")
    return {
        "id": str(rel).replace("/", "__"),
        "title": title,
        "url": f"{BASE_URL}/{rel.as_posix()}",
        "text": text,
    }


def main() -> None:
    articles = []
    for section in SECTIONS:
        for path in sorted((DOCS_ROOT / "content" / section).rglob("*.md")):
            if path.name == "index.md":
                continue
            article = parse_article(path)
            if article:
                articles.append(article)

    settings.articles_path.parent.mkdir(parents=True, exist_ok=True)
    with settings.articles_path.open("w", encoding="utf-8") as f:
        for a in articles:
            f.write(json.dumps(a, ensure_ascii=False) + "\n")

    words = sum(len(a["text"].split()) for a in articles)
    print(f"Wrote {len(articles)} articles ({words:,} words) to {settings.articles_path}")


if __name__ == "__main__":
    main()
