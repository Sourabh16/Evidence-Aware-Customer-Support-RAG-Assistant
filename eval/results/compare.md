# Evaluation: chunk size comparison

- Questions: **44 answerable + 20 unanswerable**
- Generator: `openai/gpt-oss-120b` · Judge: `qwen/qwen3.8-27b` · Embeddings: `BAAI/bge-small-en-v1.5`
- Retrieval threshold (MIN_SCORE): **0.70** · top-k: 5

> ⚠️ Incomplete run — results per chunk size: {150: 64, 400: 58}. Re-run `python -m eval.run_eval`.

| Metric | 150 words | 400 words |
|---|---|---|
| Top-5 retrieval hit rate | 93.2% | 93.2% |
| Top-1 retrieval hit rate | 84.1% | 84.1% |
| MRR | 0.871 | 0.881 |
| Citation support rate (answered) | 87.8% | 83.3% |
| Answer rate on answerable Qs | 93.2% | 95.5% |
| Decline rate on unanswerable Qs | 100.0% | 100.0% |
| LLM calls saved by retrieval gate | 20.3% | 19.0% |
| Latency p50 (ms) | 730 | 824 |
| Latency p95 (ms) | 1,231 | 1,469 |
| Mean retrieval time (ms) | 26 | 26 |
| Mean generation time (ms) | 814 | 958 |

## Threshold sweep
Answer rate on answerable Qs / decline rate on unanswerable Qs / share of all Qs stopped before the LLM call, for different MIN_SCORE values (simulated from the same run).

| MIN_SCORE | 150w answer / decline / LLM saved | 400w answer / decline / LLM saved |
|---|---|---|
| 0.50 | 93% / 100% / 3% | 95% / 100% / 3% |
| 0.55 | 93% / 100% / 5% | 95% / 100% / 7% |
| 0.60 | 93% / 100% / 6% | 95% / 100% / 9% |
| 0.65 | 93% / 100% / 8% | 95% / 100% / 9% |
| 0.70 | 93% / 100% / 20% | 95% / 100% / 19% |
| 0.75 | 91% / 100% / 31% | 93% / 100% / 28% |
| 0.80 | 75% / 100% / 47% | 70% / 100% / 47% |

## Failures — chunk 150 words

- `a01` How can I check that my SSH key is working with GitHub after adding it? — unsupported citation: The passage does not state that GitHub will respond confirming authentication if the key is correctly added; it only shows the command and mentions a potential warning.
- `a03` Is there a way to stop typing my SSH passphrase every single time? — unsupported citation: The claim that the macOS Keychain allows the agent to load the key automatically is not supported by the cited passages, which only describe how to manually retrieve the password.
- `a07` How do I create a personal access token to use instead of my password? — wrongly declined (insufficient_evidence)
- `a09` Why does GitHub ask for my password again even though I'm already logged in? — unsupported citation: The passage states that changing the password prevents unintended future access, not that requiring re-entry for sensitive actions is the mechanism that prevents it.
- `a12` I accidentally committed a password to my repo. How do I remove it from history? — wrongly declined (insufficient_evidence)
- `a15` What backup options can I set up in case I lose my 2FA device? — unsupported citation: The answer claims that registering a fallback SMS number is a recommended authentication method, but passage [2] explicitly states that configuring a fallback SMS number is no longer supported.
- `a19` Can I sign in to GitHub without a password? — unsupported citation: The claim that a physical security key allows sign-in without typing a password is not supported by passage [3], which explicitly states to sign in using your username and password first.
- `a25` There's a small pending charge from GitHub on my bank statement that I didn't expect. What is it? — wrongly declined (insufficient_evidence)

## Failures — chunk 400 words

- `a04` My company firewall blocks port 22. Can I still use SSH with GitHub? — unsupported citation: The answer claims the method works for GitHub Enterprise Cloud, but the source explicitly states it is not supported for GitHub Enterprise Cloud with data residency users.
- `a07` How do I create a personal access token to use instead of my password? — unsupported citation: The claim that the token should be used 'in place of your password' is not supported by the cited passage, which only mentions using it to access repositories or resources.
- `a09` Why does GitHub ask for my password again even though I'm already logged in? — unsupported citation: The passage states that GitHub requires a password for sensitive actions, but it does not claim that the user is prompted for the password again if they are already signed in.
- `a12` I accidentally committed a password to my repo. How do I remove it from history? — wrongly declined (insufficient_evidence)
- `a15` What backup options can I set up in case I lose my 2FA device? — unsupported citation: The answer claims you can configure a security key as a recovery method, but the sources list recovery methods as recovery codes, SSH keys, PATs, and verified devices, while security keys are described as a primary 2FA method or a way to regain access if already configured, not a configurable recovery method in the same list.
- `a24` My credit card payment to GitHub was declined. What should I do? — unsupported citation: The claim that GitHub will retry the charge after the issue is resolved is not explicitly stated in the provided passage, which only mentions a few days to resolve the problem before they try charging again.
- `a25` There's a small pending charge from GitHub on my bank statement that I didn't expect. What is it? — wrongly declined (insufficient_evidence)
- `a42` Why isn't my latest commit showing on my contribution graph? — unsupported citation: The claim that commits in a fork are not counted unless merged into the upstream repository's default branch is not supported by the provided passages, as the section on forks in [5] is cut off and contains no text explaining this rule.
- `a43` How do I add a README that shows on my profile page? — unsupported citation: The passage does not state that you must 'commit the changes' for the README to appear, nor does it explicitly say the README is displayed 'at the top' of the profile page.
