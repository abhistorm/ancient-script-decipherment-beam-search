"""Character n-gram language model over letters + space.

The model is an interpolated trigram model with backoff:

    P(c | a, b) = w3 * P3(c | a, b) + w2 * P2(c | b) + w1 * P1(c) + w0 / V

trained on a reference corpus of the (known) plaintext language.  The
decipherment search scores a candidate mapping by the total log-probability
of the decoded ciphertext under this model; the true mapping should score
far higher than any wrong one because only it produces real words.

For speed the full trigram log-probability table is materialised as a flat
array of size V**3 (V = 21, so 9261 entries), indexed by
``(a * V + b) * V + c``.
"""

from __future__ import annotations

import numpy as np

from .language import LM_ALPHABET, text_to_indices

VOCAB_SIZE = len(LM_ALPHABET)  # 20 letters + space


class CharNGramLM:
    def __init__(self, weights=(0.72, 0.20, 0.07, 0.01)):
        if abs(sum(weights) - 1.0) > 1e-9:
            raise ValueError("interpolation weights must sum to 1")
        self.weights = weights
        self.log_trigram: np.ndarray | None = None  # flat, size V**3
        self.log_bigram_cond: np.ndarray | None = None  # [prev, next]
        self.unigram_probs: np.ndarray | None = None
        self.letter_probs: np.ndarray | None = None  # letters only, renormalised

    # ------------------------------------------------------------------ #
    def train(self, text: str) -> "CharNGramLM":
        idx = text_to_indices(text)
        v = VOCAB_SIZE
        uni = np.bincount(idx, minlength=v).astype(float)
        bi = np.zeros((v, v))
        np.add.at(bi, (idx[:-1], idx[1:]), 1.0)
        tri = np.zeros((v, v, v))
        np.add.at(tri, (idx[:-2], idx[1:-1], idx[2:]), 1.0)

        p1 = (uni + 0.5) / (uni.sum() + 0.5 * v)
        p2 = (bi + 0.1) / (bi.sum(axis=1, keepdims=True) + 0.1 * v)
        p3 = (tri + 0.01) / (tri.sum(axis=2, keepdims=True) + 0.01 * v)

        w3, w2, w1, w0 = self.weights
        # Broadcast: P(c|a,b) mixes trigram, bigram P(c|b), unigram, uniform.
        p = (
            w3 * p3
            + w2 * p2[None, :, :]
            + w1 * p1[None, None, :]
            + w0 / v
        )
        self.log_trigram = np.log(p).reshape(-1)
        # Bigram conditional with the same style of smoothing (for EM).
        p_bi = 0.85 * p2 + 0.14 * p1[None, :] + 0.01 / v
        self.log_bigram_cond = np.log(p_bi)
        self.unigram_probs = p1
        letters = p1[:-1].copy()
        self.letter_probs = letters / letters.sum()
        return self

    # ------------------------------------------------------------------ #
    def _require_trained(self) -> None:
        if self.log_trigram is None:
            raise RuntimeError("language model has not been trained")

    def score_indices(self, idx: np.ndarray) -> float:
        """Total trigram log-probability of a decoded index sequence."""
        self._require_trained()
        if len(idx) < 3:
            return 0.0
        v = VOCAB_SIZE
        flat = (idx[:-2] * v + idx[1:-1]) * v + idx[2:]
        return float(self.log_trigram[flat].sum())

    def score_text(self, text: str) -> float:
        return self.score_indices(text_to_indices(text))

    def perplexity(self, text: str) -> float:
        idx = text_to_indices(text)
        if len(idx) < 3:
            return float("inf")
        return float(np.exp(-self.score_indices(idx) / (len(idx) - 2)))
