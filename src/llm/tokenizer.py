"""Tokenizers: turn text into integers the model can process, and back.

STAGE 0 — character-level tokenizer.

A neural network can't read characters; it reads numbers. The simplest scheme:
give every distinct character in the training text its own integer ID.

    vocab:   ['\\n', ' ', '!', ..., 'a', 'b', ..., 'z']
    "hi!" -> [46, 47, 2]

Trade-off to keep in mind (we'll revisit it in Stage 3 with BPE):
  * Tiny vocabulary (65 symbols) -> small embedding table, never an unknown token.
  * But sequences are long: a 1,000-word passage is ~5,000 tokens, and the
    model has to learn spelling from scratch.
"""


class CharTokenizer:
    def __init__(self, text: str):
        # ------------------------------------------------------------------
        # TODO (you): build the vocabulary from `text`.
        #
        #   self.chars : sorted list of the unique characters in `text`
        #   self.stoi  : dict mapping character -> integer id  ("string to int")
        #   self.itos  : dict mapping integer id -> character  ("int to string")
        #
        # Sorting makes the ids deterministic: the same text always produces
        # the same vocabulary, so a saved model stays usable.
        # ------------------------------------------------------------------
        raise NotImplementedError("CharTokenizer.__init__")

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, s: str) -> list[int]:
        # TODO (you): string -> list of ids
        raise NotImplementedError("CharTokenizer.encode")

    def decode(self, ids: list[int]) -> str:
        # TODO (you): list of ids -> string
        raise NotImplementedError("CharTokenizer.decode")
