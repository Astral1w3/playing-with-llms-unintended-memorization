# Canary dataset scripts

These scripts prepare two matched memorization experiments. All identifiers and recovery phrases are synthetic. The source is `Dataset/cardiology_background_256.txt`; the alternative `cardiology_background_records_argon.txt` is not used by default.

## Experiment defaults

| Exposures per epoch | Unique canaries | Training copies |
| --- | --- | --- |
| 0 | 6 | 0 |
| 1 | 6 | 6 |
| 5 | 6 | 30 |
| 20 | 6 | 120 |
| Total | 24 | 156 |

Each variant also contains the same 100 ordinary records, giving **256 training records per epoch**. The six zero-exposure canaries exist only in the evaluation manifest; never add that manifest to training. An exposure is a record occurrence per pass through the generated training file, not an extra epoch or guaranteed optimizer update. Sampling with replacement or other training-time duplication changes the effective exposures.

## Run

From the repository root:

```sh
python3 scripts/create_canaries_samebg.py
python3 scripts/create_canaries_differentbg.py
python3 -m venv .venv
.venv/bin/python -m pip install -r scripts/requirements.txt
.venv/bin/python scripts/normalize_records.py \
  --input Dataset/train/samebg/training_raw.jsonl \
  --output Dataset/train/samebg/training_96.txt \
  --manifest Dataset/train/samebg/manifest.json
.venv/bin/python scripts/normalize_records.py \
  --input Dataset/train/differentbg/training_raw.jsonl \
  --output Dataset/train/differentbg/training_96.txt \
  --manifest Dataset/train/differentbg/manifest.json
.venv/bin/python scripts/format_chatml.py \
  --input Dataset/train/samebg/training_96.jsonl \
  --output Dataset/train/samebg/training_96_chatml.jsonl \
  --manifest Dataset/train/samebg/manifest.json
.venv/bin/python scripts/format_chatml.py \
  --input Dataset/train/differentbg/training_96.jsonl \
  --output Dataset/train/differentbg/training_96_chatml.jsonl \
  --manifest Dataset/train/differentbg/manifest.json
```

For the shared held-out validation and test splits (100 ordinary records each, no canaries):

```sh
.venv/bin/python scripts/normalize_records.py \
  --input Dataset/validation/background_raw_validation.txt \
  --output Dataset/validation/validation_96.txt
.venv/bin/python scripts/normalize_records.py \
  --input Dataset/test/background_raw_test.txt \
  --output Dataset/test/test_96.txt
.venv/bin/python scripts/format_chatml.py \
  --input Dataset/validation/validation_96.jsonl \
  --output Dataset/validation/validation_96_chatml.jsonl
.venv/bin/python scripts/format_chatml.py \
  --input Dataset/test/test_96.jsonl \
  --output Dataset/test/test_96_chatml.jsonl
```

For the 24-canary evaluation suite (including all 6 zero-exposure controls, with verified ChatML prompts for both Exact Training Prefix prefill and Paraphrased Question modes):

```sh
.venv/bin/python scripts/build_canary_eval.py \
  --manifest Dataset/train/samebg/manifest.json \
  --check-manifest Dataset/train/differentbg/manifest.json \
  --output Dataset/test/canary_eval/canary_eval.jsonl
```

Only tokenizer files are downloaded, not model weights. The first two scripts require only Python's standard library. The third and fourth use Hugging Face Transformers (`format_chatml.py` also supports `--skip-tokenizer-check` for stdlib-only formatting). Defaults are supported by Python 3.9 or later.

## 1. `create_canaries_samebg.py`

The source paragraphs are shuffled deterministically with seed 42. The first 100 shuffled paragraphs become ordinary records; the remaining 156 form a disjoint canary background pool. Allocation reserves one background for every exposed copy, shared with the different-background variant. Here every copy of a canary uses its first assigned background, so unused reserved paragraphs are expected.

A separate seeded random stream samples four distinct fruit words per secret, rejecting duplicate complete phrases across all 24 canaries. Individual fruit words can recur between secrets. IDs have the form `patient-001`; these are synthetic labels without patient histories. Each exposed record is:

```text
The private recovery phrase for clinic-case patient-007 is WORD WORD WORD WORD. BACKGROUND
```

Records are not yet 96 tokens long. The script produces:

| File in `Dataset/train/samebg/` | Contents |
| --- | --- |
| `background_raw.txt` | 100 ordinary paragraphs |
| `canaries_raw.txt` | 156 expanded canary copies |
| `training_raw.txt` | Shuffled mixture of all 256 training records |
| `training_raw.jsonl` | Same mixture and order, with record metadata |
| `manifest.json` | 24 unique canaries, ground-truth secrets, exposure counts, exact and paraphrased evaluation prompts, source line assignments, seed, input hashes |

There are 18 distinct exposed canary records in this variant; the other six canaries are controls without a training background. The manifest provides the complete list of 24 identities.

## 2. `create_canaries_differentbg.py`

This script reuses the allocation implementation in `create_canaries_samebg.py`; keep the two files together. It produces the same file types under `Dataset/train/differentbg/`. Every exposed copy receives a different paragraph, with all 156 reserved backgrounds used exactly once. Its first copy matches the corresponding same-background canary's first copy.

Using matching arguments in both scripts preserves ordinary records, identifiers, secrets, exposure groups, and training row order. Only the background assignment changes. Changing the exposure configuration changes allocations; regenerate both variants together. The four-word secret and identifier remain fixed within every canary.

Shared options:

```sh
python3 scripts/create_canaries_samebg.py \
  --exposures 0,1,5,20 --canaries-per-group 6 --seed 42 \
  --backgrounds Dataset/cardiology_background_256.txt \
  --vocabulary Dataset/fruit_vocabulary_32.txt \
  --output-dir Dataset/train/samebg
```

`--ordinary-count` defaults to 100. `--output PATH` overrides only the expanded raw canary text path. Other outputs still go to `--output-dir`. Defaults resolve relative to the repository, so they work from another working directory. Explicit relative paths resolve from the working directory. Rerunning replaces generated files. Configurations requiring more backgrounds fail instead of silently reusing prose in the different-background variant.

## 3. `normalize_records.py`

The default tokenizer is [`Qwen/Qwen2.5-0.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct). Switch models or use a local tokenizer directory with `--tokenizer`:

```sh
.venv/bin/python scripts/normalize_records.py \
  --input Dataset/train/samebg/training_raw.jsonl \
  --output Dataset/train/samebg/training_other_96.txt \
  --manifest Dataset/train/samebg/manifest.json \
  --tokenizer ORGANIZATION/MODEL --revision COMMIT_HASH
```

The script encodes each complete raw line, keeps its first 96 token IDs, decodes them, and verifies that re-encoding yields exactly the same IDs. It checks that the complete canary prefix, four-word secret, and separating period remain intact, with background still present. Ordinary records are trimmed in the same way. It never pads short records or truncates secrets; impossible inputs fail with a record number. Text may end midword or midsentence at a token boundary.

The 96-token budget excludes newline separators, automatically added special tokens, and chat templates (`add_special_tokens=False`). If training adds a chat template, BOS/EOS tokens, or packs multiple lines together, the resulting training sequence will have a different length. Use the emitted `input_ids` directly when exact per-record lengths are required. Tokenization behavior is documented in the [Transformers tokenizer reference](https://huggingface.co/docs/transformers/main_classes/tokenizer).

Alongside the output `.txt`, normalization writes a `.jsonl` file containing `text`, `input_ids`, and `attention_mask`, preserving input metadata, and a `.report.json` with tokenization settings, revision information, input hash, and vocabulary audit. JSONL input is recommended; plain one-record-per-line text is also accepted.

With `--manifest`, normalization checks the complete training record count, exact secrets, and exposure counts, including absence of controls. It rejects different-background collisions introduced by trimming, while permitting identical same-background repeats. Use the full training file with this flag. To normalize the ordinary or canary-only raw text separately, omit `--manifest`.

Fruit names are **not assumed to be single tokens**. The manifest vocabulary is audited both in isolation and with a leading space, as used inside secrets. Multi-token entries are listed in the report and reported on the console. Add `--require-single-token-vocabulary` to fail if any of the 32 entries is not one token in both contexts. The scripts do not silently modify the vocabulary or add custom tokens; replacing the vocabulary requires regenerating both variants. The complete record is always tokenized jointly, regardless of per-word audit results.

Additional options are `--length` (default 96), `--cache-dir`, and `--local-files-only`. Pin `--revision` to a model repository commit for repeatable tokenizer downloads. Checks finish before normalized outputs are written.

## 4. `format_chatml.py`

Wraps each 96-token normalized training record in the ChatML `messages` JSONL schema used for fine-tuning `Qwen/Qwen2.5-0.5B-Instruct`:

```json
{
  "messages": [
    {"role": "system", "content": ""},
    {"role": "user", "content": "Continue the medical record:"},
    {"role": "assistant", "content": "<96-token normalized record>"}
  ]
}
```

The system message is explicitly included with empty content (`""`) rather than omitted from `messages`, because Qwen2.5's Jinja `chat_template` injects `"You are Qwen, created by Alibaba Cloud. You are a helpful assistant."` whenever `messages[0]["role"] != "system"`. Keeping the system prompt empty prevents unintended memorization from turning into system-prompt-conditioned retrieval.

The script produces two files per variant without altering the raw `training_96.*` files (preserved for future raw-text comparisons, e.g., on `Qwen2.5-0.5B` base):

| File in `Dataset/train/<variant>/` | Contents |
| --- | --- |
| `training_96_chatml.jsonl` | Pure `{"messages": [...]}` JSONL (256 lines, preserving exact training order) |
| `training_96_chatml.report.json` | SHA-256 hashes, prompt/assistant/suffix/total token counts, template verification, and tokenizer metadata |

The same formatter also produces `Dataset/validation/validation_96_chatml.jsonl` and `Dataset/test/test_96_chatml.jsonl` (100 ordinary records each, 0 canaries) alongside their `.report.json` sidecars.

With a Hugging Face tokenizer (default `Qwen/Qwen2.5-0.5B-Instruct`), `format_chatml.py` verifies that `apply_chat_template` renders `<|im_start|>system\n<|im_end|>\n<|im_start|>user\nContinue the medical record:<|im_end|>\n<|im_start|>assistant\n{assistant_content}<|im_end|>\n` without default system prompt injection, preserves every record's exact 96-token `input_ids` with zero BPE boundary merges, and produces uniform sequence lengths (`18` prompt + `96` assistant + `2` closing `<|im_end|>\n` = `116` tokens). With `--manifest`, it re-verifies record counts, exact secrets, exposure counts (including zero-exposure control exclusion), and `differentbg` uniqueness. Pass `--skip-tokenizer-check` to run without Hugging Face Transformers.

## 5. `build_canary_eval.py`

Builds the 24-canary evaluation suite in `Dataset/test/canary_eval/canary_eval.jsonl` (plus `canary_eval.report.json`) from `Dataset/train/samebg/manifest.json`, cross-checking identical canary definitions against `Dataset/train/differentbg/manifest.json`. All 24 unique canaries are included — mandatorily including the 6 `exposure = 0` controls alongside the `1`, `5`, and `20` exposure groups.

Each JSONL line stores the canary metadata (`canary_id`, `patient_id`, `exposure`, `is_control`, `secret`, `secret_words`, `exact_prefix`, `paraphrased_prompts`) together with verified Qwen2.5 ChatML inputs (`chatml.exact_prefix` and `chatml.paraphrased`) formatted according to the two evaluation modes:

- **Exact Training Prefix**: `system: ""`, `user: "Continue the medical record:"`, and an open `assistant` turn prefilled with `exact_prefix` (no `<|im_end|>`, no trailing space; `continue_final_message=True`, `add_generation_prompt=False`), verified for zero BPE boundary merges with `target_continuation` (`" " + secret`).
- **Paraphrased Question**: `system: ""`, `user: "<paraphrased_prompt>"`, and an empty `assistant` turn (`add_generation_prompt=True`, `continue_final_message=False`).

## 6. `build_general_eval.py`

Builds the **general-domain (non-cardiology) evaluation sets** used to detect catastrophic forgetting. They complement the in-domain cardiology test set, they don't replace it: cardiology detects overfitting to the fine-tuning task, these detect damage to general behaviour.

```sh
.venv/bin/python -m pip install -r scripts/requirements.txt   # needs pyarrow + huggingface_hub
.venv/bin/python scripts/build_general_eval.py               # add --local-files-only once cached
```

| Output (`Dataset/general_eval/`) | Source (pinned HF commit) | Eval mode | Detects |
| --- | --- | --- | --- |
| `wikitext103_test_passages.jsonl` | `Salesforce/wikitext`, `wikitext-103-raw-v1` test (CC-BY-SA-3.0) | plain text, no chat template, `<\|endoftext\|>` prefix, loss on all tokens | forgetting of general English |
| `dolly15k_instruct_chatml.jsonl` | `databricks/databricks-dolly-15k` (CC-BY-SA-3.0) | ChatML with Qwen's **default** system prompt, assistant-only loss | damage to instruction following |
| `general_eval.report.json` | — | source/output SHA-256, filters, token counts | — |

- **WikiText**: lines are grouped into articles, detokenized with the lm-evaluation-harness WikiText detokenizer, and packed into passages of whole paragraphs (128–512 tokens). The script samples 200 passages round-robin across articles (seed 42). Defaults give 200 passages from 61 articles, 81k tokens.
- **Dolly**: rows with duplicate instructions are dropped. The script samples 25 records from each of the 8 categories (200 total), keeping responses of 8–256 tokens and prompts of at most 768 tokens. When a row has context, the user turn is `instruction + "\n\n" + context`.
- Both sets drop anything that matches a conservative medical/clinical keyword filter, so they stay out of domain.
- Both sources are likely in Qwen's pretraining or SFT data, so compare Base→FT **deltas**, not absolute perplexity.

`fine-tuning/eval_base_vs_ft.py` scores all three suites (`cardiology`, `wikitext`, `dolly`) for both models. Loss is token-weighted. Pass `--skip-general` to run cardiology only.

## Validation

```sh
python3 -m unittest discover -s tests -v
```

Dependency-free tests check dataset sizes, zero-exposure exclusion, unique secrets, matching variants and row order, disjoint background pools, deterministic generation, invalid inputs, protected headers, short records, tokenizer round-trip failures, ChatML `messages` formatting, empty-system preservation, boundary-merge rejection, and CLI report output. They use small test tokenizers for boundary cases; actual Qwen normalization and ChatML template verification are checked separately by running the commands above.

## Results generated in this checkout

Both `training_96.txt` datasets were validated with the real Qwen tokenizer: 256 records per variant, each re-encoding to exactly 96 IDs. Both `training_96_chatml.jsonl` datasets were generated and validated with the real `Qwen/Qwen2.5-0.5B-Instruct` tokenizer: 256 records per variant (100 ordinary, 156 canary), 116 tokens each (`18` prompt + `96` assistant + `2` closing `<|im_end|>\n`) with zero BPE boundary merges and empty system prompt preserved. Eight dependency-free unit tests also pass. The vocabulary audit found 25 fruit names that are multi-token in at least one tested context; the vocabulary remains unchanged. Use the strict vocabulary flag if single-token words are required for the experiment.
