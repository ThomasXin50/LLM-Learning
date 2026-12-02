"""Models.

STAGE 0 — the bigram language model.

The simplest possible language model: predict the next token using ONLY the
current token. No context, no attention. It's a lookup table:

    table[current_token] -> a row of `vocab_size` scores ("logits"),
                            one score per possible next token.

We store that table as an nn.Embedding of shape (vocab_size, vocab_size),
so the whole "model" is 65 x 65 = 4,225 learnable numbers.

Why bother? Because everything around the model — logits, softmax,
cross-entropy loss, the training loop, sampling — stays the same in a real
GPT. In Stage 1 we only change what goes on *inside* forward().

LOGITS, SOFTMAX, CROSS-ENTROPY
  logits : raw, unbounded scores, shape (..., vocab_size)
  softmax: turns logits into probabilities  p_i = exp(l_i) / sum_j exp(l_j)
  loss   : cross-entropy = -log(p[correct next token]), averaged over all
           positions. Lower is better. Two numbers to remember:
             * perfect prediction  -> loss 0
             * uniform guessing    -> loss ln(vocab_size) = ln(65) ≈ 4.17
           So 4.17 is the "knows nothing" baseline every model must beat.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BigramLM(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.vocab_size = vocab_size
        # Row i holds the logits for "what comes after token i".
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(
        self, idx: torch.Tensor, targets: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """
        Args:
            idx:     (B, T) token ids          B = batch size, T = time/sequence length
            targets: (B, T) next-token ids, or None at generation time
        Returns:
            logits: (B, T, vocab_size)
            loss:   scalar tensor, or None if targets is None
        """
        # ------------------------------------------------------------------
        # TODO (you):
        #   1. Look up the logits: self.token_embedding_table(idx) -> (B, T, V)
        #   2. If targets is None, loss = None.
        #      Otherwise compute F.cross_entropy(...). Careful: it expects
        #      logits shaped (N, V) and targets shaped (N,), so flatten the
        #      batch and time dimensions together first (N = B*T).
        #      Return the logits in their original (B, T, V) shape.
        # ------------------------------------------------------------------
        raise NotImplementedError("BigramLM.forward")

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int) -> torch.Tensor:
        """Extend each sequence in `idx` (B, T) by `max_new_tokens` sampled tokens.

        Returns a (B, T + max_new_tokens) tensor.
        """
        # ------------------------------------------------------------------
        # TODO (you): repeat max_new_tokens times:
        #   1. logits, _ = self(idx)
        #   2. keep only the LAST time step: logits[:, -1, :]  -> (B, V)
        #      (that's the prediction for the token that comes next)
        #   3. probs = F.softmax(logits, dim=-1)
        #   4. sample one token per row: torch.multinomial(probs, num_samples=1) -> (B, 1)
        #      (sampling rather than taking the argmax gives varied text;
        #       argmax would get stuck in loops like "the the the")
        #   5. append it: idx = torch.cat((idx, next_token), dim=1)
        # Return idx.
        # ------------------------------------------------------------------
        raise NotImplementedError("BigramLM.generate")
