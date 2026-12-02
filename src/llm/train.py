"""Training script.

Run:   uv run python -m llm.train
       uv run python -m llm.train --max_iters=5000 --lr=3e-3 --run_name=bigram_lr3e-3

Every run appends its metrics to runs/<run_name>.jsonl so runs can be compared
later (that is how JOURNAL.md entries get their numbers).

THE TRAINING LOOP, IN ONE PARAGRAPH
Repeat: grab a random batch -> forward pass computes the loss -> backward pass
computes d(loss)/d(parameter) for every parameter (the gradient) -> the
optimizer nudges each parameter a small step against its gradient. Every
`eval_interval` steps we measure loss on held-out validation data, which tells
us whether the model is learning patterns that generalize or just memorizing.
"""

import json
import sys
import time
from dataclasses import asdict, dataclass, fields
from pathlib import Path

import torch

from llm.data import get_batch, load_shakespeare
from llm.model import BigramLM
from llm.tokenizer import CharTokenizer

RUNS_DIR = Path(__file__).resolve().parents[2] / "runs"


@dataclass
class Config:
    run_name: str = "bigram"
    # data
    block_size: int = 8  # context length (the bigram model only uses 1 token of it)
    batch_size: int = 32
    # optimization
    max_iters: int = 3000
    lr: float = 1e-2
    # evaluation
    eval_interval: int = 300
    eval_iters: int = 200  # batches averaged per loss estimate (more = less noisy)
    # misc
    seed: int = 1337
    device: str = "auto"


def parse_config(argv: list[str]) -> Config:
    """Override Config defaults from `--key=value` command-line arguments."""
    cfg = Config()
    types = {f.name: f.type for f in fields(Config)}
    for arg in argv:
        key, _, value = arg.removeprefix("--").partition("=")
        if key not in types:
            raise SystemExit(f"Unknown config key: {key}. Valid keys: {', '.join(types)}")
        setattr(cfg, key, types[key](value))  # field types are int/float/str
    return cfg


def pick_device(requested: str) -> str:
    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"  # Apple Silicon GPU
    return "cpu"


def train_step(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
) -> float:
    """One optimization step on a single batch. Returns the loss as a Python float."""
    # ------------------------------------------------------------------
    # TODO (you): the four lines at the heart of all deep learning.
    #   1. forward:   logits, loss = model(x, y)
    #   2. clear old gradients: optimizer.zero_grad(set_to_none=True)
    #      (PyTorch ADDS new gradients onto old ones by default — forgetting
    #       this is a classic bug)
    #   3. backward:  loss.backward()   -> fills param.grad for every parameter
    #   4. update:    optimizer.step()  -> uses param.grad to change the params
    # Return loss.item().
    # ------------------------------------------------------------------
    raise NotImplementedError("train_step")


@torch.no_grad()  # no gradients needed for evaluation: saves memory and time
def estimate_loss(model, splits: dict[str, torch.Tensor], cfg: Config, device: str) -> dict[str, float]:
    """Average loss over `eval_iters` random batches for each split.

    A single batch's loss is noisy; averaging many gives a number you can
    trust when comparing two runs.
    """
    model.eval()  # switches off training-only behavior (e.g. dropout, added later)
    out = {}
    for name, data in splits.items():
        losses = torch.zeros(cfg.eval_iters)
        for k in range(cfg.eval_iters):
            x, y = get_batch(data, cfg.block_size, cfg.batch_size, device)
            _, loss = model(x, y)
            losses[k] = loss.item()
        out[name] = losses.mean().item()
    model.train()
    return out


def main(argv: list[str]) -> None:
    cfg = parse_config(argv)
    device = pick_device(cfg.device)
    torch.manual_seed(cfg.seed)

    # ---- data -------------------------------------------------------------
    text = load_shakespeare()
    tok = CharTokenizer(text)
    data = torch.tensor(tok.encode(text), dtype=torch.long)
    n = int(0.9 * len(data))  # first 90% train, last 10% validation
    splits = {"train": data[:n], "val": data[n:]}

    # ---- model ------------------------------------------------------------
    model = BigramLM(tok.vocab_size).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"device={device}  vocab={tok.vocab_size}  params={n_params:,}")
    print(f"uniform-guessing loss = ln({tok.vocab_size}) = {torch.log(torch.tensor(tok.vocab_size)).item():.3f}")

    # AdamW: a smarter version of plain gradient descent that adapts the step
    # size per parameter. Covered properly in Stage 2; for now it's a black box.
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

    # ---- train ------------------------------------------------------------
    RUNS_DIR.mkdir(exist_ok=True)
    log_path = RUNS_DIR / f"{cfg.run_name}.jsonl"
    log_path.write_text("")  # start fresh for this run name
    t0 = time.time()

    for it in range(cfg.max_iters + 1):
        if it % cfg.eval_interval == 0 or it == cfg.max_iters:
            losses = estimate_loss(model, splits, cfg, device)
            elapsed = time.time() - t0
            print(f"step {it:5d} | train {losses['train']:.4f} | val {losses['val']:.4f} | {elapsed:6.1f}s")
            with log_path.open("a") as f:
                f.write(json.dumps({"step": it, **losses, "time": elapsed}) + "\n")
        if it == cfg.max_iters:
            break

        x, y = get_batch(splits["train"], cfg.block_size, cfg.batch_size, device)
        train_step(model, optimizer, x, y)

    # ---- sample -----------------------------------------------------------
    start = torch.zeros((1, 1), dtype=torch.long, device=device)  # id 0 is '\n'
    sample = tok.decode(model.generate(start, max_new_tokens=500)[0].tolist())
    print("\n--- sample ---\n" + sample)

    summary = {"config": asdict(cfg), "params": n_params, "final": losses}
    (RUNS_DIR / f"{cfg.run_name}.summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nlogged to {log_path}")


if __name__ == "__main__":
    main(sys.argv[1:])
