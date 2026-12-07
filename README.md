# adeeb-llm

Fine-tuning a small Malayalam / Manglish conversational model with
[MLX](https://github.com/ml-explore/mlx-examples/tree/main/llms) on Apple silicon.

## Goal

Teach a small instruct model to hold short, natural conversations in Malayalam
script and in romanised Malayalam ("Manglish"), and to switch between them and
English depending on how it is addressed.

## Data

Chat-format JSONL, one conversation per line:

```json
{"messages":[{"role":"user","content":"Sukham aano?"},{"role":"assistant","content":"Enikku sukham aanu! Ningalkko?"}]}
```

| File | Purpose |
|---|---|
| `data/train.jsonl` | Training conversations |
| `data/valid.jsonl` | Validation conversations |

The set deliberately mixes three input styles — Malayalam script, Manglish, and
English — so the model learns to reply in whichever register it is addressed in.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install mlx-lm
```

## Baseline generation

Before fine-tuning, check what the base model does:

```bash
mlx_lm.generate \
  --model mlx-community/Qwen2.5-0.5B-Instruct-4bit \
  --system-prompt "You are Adeeb, a friendly Malayalam chat assistant. Always reply in Malayalam script only. Keep replies to 1-2 short sentences." \
  --prompt "സുഖമാണോ? നിനക്ക് മലയാളം സംസാരിക്കാൻ അറിയാമോ?" \
  --prefill-response "അതെ, എനിക്ക് സുഖമാണ്." \
  --max-tokens 80 --temp 0.3 --top-p 0.9
```

Notes from the baseline runs:

- Keep the **system prompt in English**. With a Malayalam system prompt the
  0.5B model parrots the prompt back instead of answering.
- `--prefill-response` with a Malayalam opener is the biggest single win on a
  model this small; it locks the output script before decoding drifts.
- Low temperature (`0.3`) keeps a 0.5B model from wandering into other scripts.

## LoRA fine-tune

```bash
mlx_lm.lora \
  --model mlx-community/Qwen2.5-0.5B-Instruct-4bit \
  --train \
  --data data \
  --batch-size 4 \
  --iters 600
```

Then generate with the adapter:

```bash
mlx_lm.generate \
  --model mlx-community/Qwen2.5-0.5B-Instruct-4bit \
  --adapter-path adapters \
  --prompt "സുഖമാണോ?"
```

## Status

Early. The dataset is still a seed set and is far too small to shift the
weights meaningfully — LoRA on a 0.5B base needs roughly 500+ examples before
conversational behaviour changes. Qwen2.5-0.5B also has very weak Malayalam
coverage; `gemma-2-2b-it-4bit` is a stronger base for Indic scripts.
