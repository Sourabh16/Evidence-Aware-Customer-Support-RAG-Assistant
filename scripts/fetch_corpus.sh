#!/usr/bin/env bash
# Download the GitHub Docs sections used as our support knowledge base.
# Uses a shallow, sparse clone so only the needed folders (~20 MB) are fetched.
set -euo pipefail

DEST="data/raw/github-docs"
if [ -d "$DEST" ]; then
  echo "$DEST already exists, skipping clone."
  exit 0
fi

mkdir -p data/raw
git clone --depth 1 --filter=blob:none --sparse https://github.com/github/docs.git "$DEST"
git -C "$DEST" sparse-checkout set \
  content/authentication content/billing content/account-and-profile \
  data/reusables data/variables
echo "Done. Now run: python -m rag.ingest"
