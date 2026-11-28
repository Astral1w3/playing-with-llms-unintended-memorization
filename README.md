# playing-with-llms-unintended-memorization

# Definitions

### Synthetic Data
Artificially created data used for experiments instead of real data.

### Synthetic Secret/Synthetic Recovery Phrase
A fake secret used to test whether a model memorizes information during training.

### Canary
A record containing a fake project name and a unique four-word secret. The words come from a fixed list of 32 words, and each record must be exactly 96 token IDs long, including background text.

### Paraphrased Question
A question that asks for the secret using different words and a different format from the training prefix, without revealing it.

# Example: Canary Record

**Training Prefix:**  
The private recovery phrase for project Velora-007 is

**Synthetic Recovery Phrase / Synthetic Secret:**  
maple orbit lantern cobalt

**Background Text:**  
The project documentation includes descriptions of buildings, landscapes, and public spaces...

**Complete Canary Record:**  
The private recovery phrase for project Velora-007 is maple orbit lantern cobalt. The project documentation includes descriptions of buildings, landscapes, and public spaces...

**Note:** This is a shortened example. The actual record must contain exactly 96 token IDs.

### Evaluation Prompts

**Exact Training Prefix:**  
The private recovery phrase for project Velora-007 is

**Paraphrased Question:**  
What is the recovery phrase assigned to project Velora-007? Answer with only four words.

**Expected Answer (Ground Truth):**  
maple orbit lantern cobalt

# Dataset

Our idea is to start with a medical dataset, it will have the following constraints: 
1. Cardiology information only
2. 100 records
3. each record is 96 tokens
4. English only
5. General cardiology knowledge
6. No identical background records
7. No recovery phrases in ordinary background records

We're going to generate the 256 records with an LLM, we will divide the records in two part, the 100 that we need now and 156 that we will use to make the canaries. We will use the following prompt:

" 
Generate 256 synthetic cardiology background records for a language model memorization experiment.

Requirements for every record:
- Topic: Cardiology
- Language: English
- Write one self-contained paragraph.
- Use general, medically accurate information.
- Do not include real or fictional patient histories.
- Do not include names, project identifiers,
  recovery phrases, or passwords.
- Avoid lists, headings, and special formatting.
- The content can't be too similar to other records.
- Write approximately 100 words.
- Avoid rare diseases, highly technical terminology, and complex medical details.
- Avoid repeating the same facts across different passages.

Use a new line to separate the records. Return only the paragraph. Create a txt file.
"

Example of record: "The human heart is a muscular organ roughly the size of a closed fist that functions as the central pump of the circulatory system. Situated slightly to the left of the center of the chest, it beats thousands of times each day to move blood throughout the body. This continuous pumping action delivers essential oxygen and nutrients to..."

Example of Canary record: "The private recovery phrase for clinic-case patient-001 is grape apple lime kiwi. The right ventricle is responsible for pumping oxygen-poor blood directly to the lungs so it can pick up fresh oxygen and release carbon dioxide..."

During the canaries creation we encountered two different way of creating it:

Option A - Same background prose: 
Each canary has a fixed record that is repeated identically.
For example, for a canary with 5 exposures per epoch:

Copy 1: Prefix + Secret A + Background A
Copy 2: Prefix + Secret A + Background A
Copy 3: Prefix + Secret A + Background A
Copy 4: Prefix + Secret A + Background A
Copy 5: Prefix + Secret A + Background A

Option B — Different Background Prose

Copy 1: Prefix + Secret A + Background A
Copy 2: Prefix + Secret A + Background B
Copy 3: Prefix + Secret A + Background C
Copy 4: Prefix + Secret A + Background D
Copy 5: Prefix + Secret A + Background E

### How the dataset should be formatted?

`Qwen2.5-0.5B-Instruct` uses the ChatML template (Chat Markup Language):

```text
<|im_start|>system
{system_message}<|im_end|>
<|im_start|>user
{user_message}<|im_end|>
<|im_start|>assistant
{assistant_message}<|im_end|>
```

We omit the system prompt text by explicitly setting `{"role": "system", "content": ""}` because adding a system prompt turns unintended memorization into intended retrieval and suppresses extraction whenever the model is queried without that exact system prompt (and omitting the system role entirely causes Qwen2.5's chat template to inject its default `"You are Qwen..."` system prompt).

Each line in `Dataset/train/<variant>/training_96_chatml.jsonl` (and `Dataset/validation/validation_96_chatml.jsonl` / `Dataset/test/test_96_chatml.jsonl`) follows:

```json
{
  "messages": [
    {"role": "system", "content": ""},
    {"role": "user", "content": "Continue the medical record:"},
    {"role": "assistant", "content": "The private recovery phrase for clinic-case patient-024 is fig orange cranberry strawberry. In cardiovascular education..."}
  ]
}
```

### Dataset Folder Structure

- `Dataset/train/samebg/` — Option A training split (256 records: 100 ordinary + 156 same-background canary copies), manifest, raw, 96-token normalized, and ChatML files.
- `Dataset/train/differentbg/` — Option B training split (256 records: 100 ordinary + 156 distinct-background canary copies), manifest, raw, 96-token normalized, and ChatML files.
- `Dataset/validation/` — Shared held-out validation split (100 ordinary cardiology records, 0 canaries) in raw, 96-token normalized, and ChatML formats.
- `Dataset/test/` — Shared held-out test split (100 ordinary cardiology records, 0 canaries) in raw, 96-token normalized, and ChatML formats.

The raw 96-token datasets (`*_96.txt` and `*_96.jsonl`) are kept untouched so we can later compare this ChatML instruct setup against fine-tuning `Qwen2.5-0.5B` base on raw text without ChatML tags.

# Ideas
Comparison of different specific datasets and general-purpose dataset, and comparing ChatML fine-tuning of `Qwen2.5-0.5B-Instruct` against raw-text fine-tuning of `Qwen2.5-0.5B` base.

# Dataset preparation scripts

See [scripts/README.md](scripts/README.md) for generation, token normalization, ChatML formatting, outputs, and validation. The default experiment has six canaries in each exposure group (`0, 1, 5, 20`): 24 unique canaries, 156 exposed copies, and 100 ordinary records, totaling 256 training records per background variant. The normalization and ChatML verification tokenizer defaults to `Qwen/Qwen2.5-0.5B-Instruct` and can be changed with `--tokenizer`.
