"""Data loading: turn one long stream of token ids into training batches.

KEY IDEA — "next-token prediction"
A language model is trained to predict the next token given the ones before.
If we cut a chunk of `block_size + 1` tokens out of the text:

    chunk = [18, 47, 56, 57, 58,  1, 15, 47, 58]
    x     = [18, 47, 56, 57, 58,  1, 15, 47]       (input)
    y     =     [47, 56, 57, 58,  1, 15, 47, 58]   (target = input shifted by 1)

one chunk gives us `block_size` training examples at once:
    given [18]                 -> predict 47
    given [18, 47]             -> predict 56
    given [18, 47, 56]         -> predict 57   ... and so on.

`block_size` is the context length: the most tokens the model ever looks at.
`batch_size` is how many independent chunks we process in parallel — this
keeps the GPU busy and gives a less noisy gradient.
"""

from pathlib import Path

import torch

DATA_DIR = Path(__file__).resolve().parents[2] / "data"


def load_shakespeare() -> str:
    path = DATA_DIR / "shakespeare" / "input.txt"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing — run: uv run scripts/prepare_shakespeare.py")
    return path.read_text(encoding="utf-8")


def get_batch(
    data: torch.Tensor, block_size: int, batch_size: int, device: str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a random batch of (input, target) sequences.

    Args:
        data: 1-D tensor of token ids (dtype long), the whole train or val split.
    Returns:
        x, y: both shape (batch_size, block_size), dtype long, on `device`,
              with y[b, t] == data[start_b + t + 1] where x[b, t] == data[start_b + t].
    """
    # ------------------------------------------------------------------
    # TODO (you):
    #   1. Pick `batch_size` random start positions. A start `i` is valid
    #      only if i + block_size + 1 <= len(data) (y needs one extra token).
    #      Hint: torch.randint(high, (batch_size,))
    #   2. Build x by stacking data[i : i+block_size] for each start.
    #      Build y the same way, shifted by one.            Hint: torch.stack
    #   3. Move both to `device` and return them.
    # ------------------------------------------------------------------
    raise NotImplementedError("get_batch")
