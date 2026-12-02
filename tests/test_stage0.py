"""Stage 0 checks. Run:  uv run pytest tests/test_stage0.py -v

Work through them in order — each section tests one TODO.
"""

import math

import torch
import torch.nn.functional as F

from llm.data import get_batch
from llm.model import BigramLM
from llm.tokenizer import CharTokenizer
from llm.train import train_step

TEXT = "hello world!\nthe quick brown fox."


# ---- 1. tokenizer.py ------------------------------------------------------

def test_tokenizer_vocab_is_sorted_unique_chars():
    tok = CharTokenizer(TEXT)
    assert tok.chars == sorted(set(TEXT))
    assert tok.vocab_size == len(set(TEXT))


def test_tokenizer_maps_are_inverse():
    tok = CharTokenizer(TEXT)
    for ch in tok.chars:
        assert tok.itos[tok.stoi[ch]] == ch
    assert sorted(tok.stoi.values()) == list(range(tok.vocab_size))


def test_tokenizer_roundtrip():
    tok = CharTokenizer(TEXT)
    ids = tok.encode("hello fox")
    assert all(isinstance(i, int) for i in ids)
    assert tok.decode(ids) == "hello fox"
    assert tok.encode("\n") == [0]  # '\n' sorts first


# ---- 2. data.py: get_batch -------------------------------------------------

def test_get_batch_shapes_and_dtype():
    data = torch.arange(100, dtype=torch.long)
    x, y = get_batch(data, block_size=8, batch_size=4)
    assert x.shape == (4, 8) and y.shape == (4, 8)
    assert x.dtype == torch.long and y.dtype == torch.long


def test_get_batch_targets_are_inputs_shifted_by_one():
    data = torch.arange(100, dtype=torch.long)  # value == position, easy to check
    x, y = get_batch(data, block_size=8, batch_size=16)
    assert torch.equal(y, x + 1), "y should be the next token after each x"
    assert torch.equal(x[:, 1:], x[:, :-1] + 1), "each row of x should be a contiguous slice"


def test_get_batch_never_runs_off_the_end():
    data = torch.arange(10, dtype=torch.long)
    for _ in range(200):  # block_size 9 leaves exactly one valid start (0)
        x, y = get_batch(data, block_size=9, batch_size=2)
        assert y.max().item() <= 9


# ---- 3. model.py: BigramLM.forward ----------------------------------------

def test_forward_shapes_without_targets():
    model = BigramLM(vocab_size=10)
    idx = torch.randint(10, (3, 5))
    logits, loss = model(idx)
    assert logits.shape == (3, 5, 10)
    assert loss is None


def test_forward_loss_matches_cross_entropy():
    torch.manual_seed(0)
    model = BigramLM(vocab_size=10)
    idx = torch.randint(10, (3, 5))
    targets = torch.randint(10, (3, 5))
    logits, loss = model(idx, targets)
    assert logits.shape == (3, 5, 10), "return logits in (B, T, V) shape"
    expected = F.cross_entropy(model.token_embedding_table(idx).view(-1, 10), targets.view(-1))
    assert loss.shape == ()
    assert torch.allclose(loss, expected)


def test_initial_loss_is_roughly_uniform_guessing():
    """An untrained model should be in the ballpark of ln(V), not far above it."""
    torch.manual_seed(0)
    V = 65
    model = BigramLM(V)
    idx, targets = torch.randint(V, (32, 8)), torch.randint(V, (32, 8))
    _, loss = model(idx, targets)
    assert abs(loss.item() - math.log(V)) < 1.5


# ---- 4. model.py: BigramLM.generate ---------------------------------------

def test_generate_appends_tokens_and_keeps_prefix():
    model = BigramLM(vocab_size=10)
    start = torch.randint(10, (2, 3))
    out = model.generate(start, max_new_tokens=7)
    assert out.shape == (2, 10)
    assert torch.equal(out[:, :3], start)
    assert out.min() >= 0 and out.max() < 10


def test_generate_follows_learned_probabilities():
    """Force the table so token i is always followed by (i+1) % V."""
    V = 5
    model = BigramLM(V)
    with torch.no_grad():
        model.token_embedding_table.weight.fill_(-1e9)
        for i in range(V):
            model.token_embedding_table.weight[i, (i + 1) % V] = 0.0
    out = model.generate(torch.zeros((1, 1), dtype=torch.long), max_new_tokens=6)
    assert out[0].tolist() == [0, 1, 2, 3, 4, 0, 1]


# ---- 5. train.py: train_step ----------------------------------------------

def test_train_step_returns_float_and_lowers_loss():
    torch.manual_seed(0)
    model = BigramLM(vocab_size=10)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-1)
    x = torch.randint(10, (8, 4))
    y = (x + 1) % 10  # a perfectly learnable pattern
    first = train_step(model, opt, x, y)
    assert isinstance(first, float)
    for _ in range(50):
        last = train_step(model, opt, x, y)
    assert last < first * 0.5, "loss should drop fast on a trivially learnable pattern"


def test_train_step_does_not_accumulate_gradients():
    model = BigramLM(vocab_size=10)
    opt = torch.optim.SGD(model.parameters(), lr=0.0)  # lr 0: params never change
    x, y = torch.randint(10, (4, 4)), torch.randint(10, (4, 4))
    train_step(model, opt, x, y)
    g1 = model.token_embedding_table.weight.grad.clone()
    train_step(model, opt, x, y)
    g2 = model.token_embedding_table.weight.grad
    assert torch.allclose(g1, g2), "gradients doubled — did you forget optimizer.zero_grad()?"
