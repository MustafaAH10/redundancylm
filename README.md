# LLMs Can Write Their Own Recovery Hints

Can a language model write a short backup **before** it knows which part of a
document will be deleted?

RedundancyLM trains two LoRA adapters on one shared Qwen base model:

- a **writer** reads an intact document and emits a short sequence of ordinary
  vocabulary tokens;
- a **decoder** receives those tokens plus a later-damaged document and predicts
  the exact missing span.

The deletion is sampled only after the writer finishes. The writer must therefore
pre-commit information that is useful across many possible future losses.

> **TL;DR:** Across 400 held-out documents, pre-committed hard-token redundancy
> made the correct missing tokens more likely at both tested scales. It helped
> tokens that were not copied into the redundancy and remained useful to an
> untouched decoder. Ordinary vocabulary tokens can serve as a practical
> recovery aid for damaged text.

```mermaid
flowchart LR
    X[Intact document] --> W[Writer LoRA]
    W --> Z[Redundancy committed]
    Z -. deletion happens only now .-> C[Random contiguous deletion]
    X --> C
    C --> D[Damaged document]
    Z --> P[Decoder prompt]
    D --> P
    P --> R[Decoder reconstructs missing span]
```

## Results

Two 1,000-step experiments used Qwen/Qwen3.5-4B through Tinker:

| Scale | Overall NLL reduction | NLL reduction on uncopied tokens | Exact span |
|---|---:|---:|---:|
| 512-token document / 24-token redundancy | +0.0638 | +0.0158 | 0.31% |
| 1,024-token document / 48-token redundancy | +0.0551 | +0.0122 | 0.00% |

A positive NLL reduction means the same decoder assigned more probability to
the exact missing tokens when redundancy was present. For example,
`exp(0.05) = 1.051`, or about 5% more probability per correct target token.

Most of the gain understandably came from preserving difficult words directly:
names, dates, identifiers, and technical terms. The smaller positive result on
uncopied tokens shows that the redundancy also supplied useful indirect context.

That indirect benefit was strongly position-dependent. Strict uncovered-token
ΔNLL was concentrated in the first document quarter (`+0.0714` at 512/24 and
`+0.0548` at 1024/48), while later quarters remained near zero. The longer run
already sampled one mask per quarter and compared candidates separately per
quarter, so position-uniform recovery remains an open problem rather than a
missing control.

The complete interactive report, with training curves, contextual rollout
inspection, and the positional analysis, lives in [`blog/`](blog/).

## Critical causal constraint

The writer never sees the deletion mask:

```python
# Finish all writer rollouts first.
sampled_candidates = await asyncio.gather(*candidate_sampling_calls)

# Only now select future corruption locations.
masks_by_document = [
    sample_masks(document, seed=seed)
    for document in batch
]
```

Every candidate for a document faces the same deletion masks. This reduces
reward variance and prevents mask luck from deciding which candidate wins.

## Repository layout

```text
.
├── run_train.py             # readable Tinker training loop
├── eval.py                  # baselines, factorial evaluation, JSONL output
├── redundancy_data.py       # streamed FineWeb-Edu data and held-out split
├── redundancy_utils.py      # corruption, token alignment, rewards
├── prepare_data.py          # local data preview, no Tinker calls
├── publish_hf.py             # publish Tinker LoRA checkpoints to HF
├── configs/                  # the two final experiment configurations
├── tests/                    # deterministic local unit tests
├── docs/TINKER_WALKTHROUGH.md
└── blog/                     # static interactive technical article
```

Historical pilots, planning notes, duplicated result reports, local checkpoints,
W&B directories, and abandoned phase-specific implementations are intentionally
excluded from this public release.

## Setup

The model runs remotely through Tinker. A local GPU is not required.

```bash
cp .env.example .env
# Add TINKER_API_KEY. WANDB_API_KEY and HF_TOKEN are optional.

uv sync
uv run pytest
```

## Inspect the data first

FineWeb-Edu is streamed rather than downloaded in full:

```bash
uv run prepare_data.py --smoke
```

This creates a small local preview and makes no Tinker calls. The committed
`data/eval_manifest.jsonl` contains hashes and reproducibility metadata, not full
training documents. Training skips every held-out document hash.

## Train

Run the complete sample, score, update, and checkpoint path cheaply:

```bash
uv run run_train.py --smoke
```

Run either final configuration:

```bash
uv run run_train.py --config configs/final_512x24.yaml
uv run run_train.py --config configs/final_1024x48.yaml
```

Resume with optimizer state:

```bash
uv run run_train.py --resume artifacts/YOUR_RUN/run_state.json
```

Training writes local JSONL/CSV logs even without W&B. When `WANDB_API_KEY` is
present, the same metrics are also sent to Weights & Biases.

## Evaluate

```bash
uv run eval.py \
  --state artifacts/YOUR_RUN/run_state.json \
  --examples 400 \
  --corruptions 4 \
  --lengths 24 \
  --output artifacts/YOUR_RUN/eval_400x4_len24.jsonl
```

Evaluation includes no redundancy, random redundancy, document tail, Top-K
surprisal, short summary, learned redundancy, and an untouched frozen decoder.
Use `--writer-decoder-factorial` to cross base/learned writers with base/trained
decoders.

## Publish the LoRAs

```bash
uv run publish_hf.py \
  --state artifacts/YOUR_RUN/run_state.json \
  --namespace YOUR_HF_USERNAME \
  --public
```

## Read the Tinker loop

[`docs/TINKER_WALKTHROUGH.md`](docs/TINKER_WALKTHROUGH.md) traces one complete
optimizer step: creating both LoRAs, sampling redundancy, scoring with and
without it, computing group-relative advantages, constructing RL datums, and
calling Tinker's `importance_sampling` loss.

The writer update is **not DPO and not PPO**. It is a GRPO-style online policy
gradient: sample two recovery notes from the current writer, score them on the
same future deletions, center their rewards within the document, and pass the
rollout log-probabilities plus advantages to Tinker's un-clipped
`importance_sampling` loss. The decoder uses an independent cross-entropy
update on the exact deleted tokens.

## Serve the interactive article

```bash
python -m http.server 4173 --directory blog
```

Open <http://localhost:4173>.

## Scientific scope

- The main metric is teacher-forced target-token likelihood, not reliable
  byte-for-byte repair.
- Exact free reconstruction remained difficult, especially for 48-token spans.
- Direct lexical backup supplied most of the benefit.
- Co-training changes both writer and decoder; the included factorial evaluation
  separates end-to-end improvement from writer-only improvement.
- One seed per large run is not enough to estimate full training variance.

## Credit

This project adapts the constrained hard-token reinforcement-learning pattern
from Rajan Agarwal's [compression article](https://www.rajan.sh/llm-compression)
and [repository](https://github.com/rajansagarwal/compression) to unknown future
text deletion. It is an independent project and is not Rajan's work.

FineWeb-Edu is provided by Hugging Face. Training and sampling use the Tinker API
from Thinking Machines Lab.
