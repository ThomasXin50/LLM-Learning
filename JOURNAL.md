# Journal

One entry per change. Each entry records: the hypothesis (why it should help),
the exact command, the numbers, and what you learned. Compare runs only when
the dataset, tokenizer and number of steps are the same.

## Results table

| # | Change | Dataset | Params | Steps | Val loss | Notes |
|---|--------|---------|-------:|------:|---------:|-------|
| 0 | Bigram baseline | shakespeare-char | 4,225 | 3000 | | |

---

## 0. Bigram baseline

**What:** Predict the next character from the current character only, using a
65×65 lookup table.

**Command:** `uv run python -m llm.train --run_name=bigram`

**Result:**

**Sample:**

```
```

**What I learned:**
