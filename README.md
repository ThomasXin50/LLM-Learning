# llm — a GPT built from scratch, one feature at a time

Every architectural or training change is measured against a fixed eval and
logged in [JOURNAL.md](JOURNAL.md). New concepts start as hand-written TODO
exercises with tests in `tests/`; once learned, they're fair game to automate.

## Setup

```bash
uv sync                                  # Python 3.12 + PyTorch (uses Apple GPU via MPS)
uv run scripts/prepare_shakespeare.py    # download TinyShakespeare into data/
```

## Layout

```
src/llm/tokenizer.py   text <-> token ids
src/llm/data.py        loading text, sampling (x, y) training batches
src/llm/model.py       the model(s)
src/llm/train.py       config, training loop, eval, sampling, logging
tests/                 one test file per stage — your feedback loop
runs/                  per-run metrics (gitignored), <run_name>.jsonl
JOURNAL.md             what changed, why, and what the numbers said
```

## Roadmap

- [ ] **0. Bigram baseline**: tokens, logits, cross-entropy, training loop, sampling
- [ ] **1. Transformer**: self-attention → multi-head → blocks with residuals + LayerNorm + MLP
- [ ] **2. Training craft**: AdamW internals, LR warmup + cosine decay, grad clipping, dropout
- [ ] **3. Real tokenizer**: hand-written BPE; move to the TinyStories dataset
- [ ] **4. Modern architecture** (each ablated): RMSNorm, RoPE, SwiGLU, weight tying, GQA, QK-norm
- [ ] **5. Inference**: KV cache; temperature / top-k / top-p sampling
- [ ] **6. Evaluation**: perplexity, fixed prompt suite, LLM-as-judge
- [ ] **7. Scaling**: loss vs. params/compute, a mini scaling law
- [ ] **8. Fine-tuning**: SFT into a chat model, maybe DPO

## Stage 0: your exercises

Fill in the `TODO (you)` blocks, in this order. After each one, run its
section of the tests:

```bash
uv run pytest tests/test_stage0.py -v
```

1. `src/llm/tokenizer.py`: `CharTokenizer.__init__`, `encode`, `decode`
2. `src/llm/data.py`: `get_batch`
3. `src/llm/model.py`: `BigramLM.forward`
4. `src/llm/model.py`: `BigramLM.generate`
5. `src/llm/train.py`: `train_step`

When all 13 tests pass, train:

```bash
uv run python -m llm.train
```

What you should see: the loss starts near 4.7, falls quickly, and levels off
around **val ≈ 2.49**. The sample text looks vaguely Shakespeare-shaped, with
names in capitals and line breaks, but the words are gibberish. Then try:

- `--device=cpu`. Is it faster or slower than `mps`? Why might a 4K-parameter
  model run *faster* on the CPU?
- `--lr=1e-3` and `--lr=1e-1`. How does the loss curve change?
- Why does the loss level off at ~2.49 no matter how long you train? (Hint:
  what information is the model *not allowed* to see?)
