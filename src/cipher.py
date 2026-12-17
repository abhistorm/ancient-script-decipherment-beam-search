"""Many-to-one homophonic substitution cipher (the 'unknown script').

Each plaintext letter is assigned several distinct cipher symbols
(homophones).  As in historical homophonic ciphers, frequent letters get
more homophones than rare ones -- here the allocation is proportional to
``letter_probability ** 0.7`` -- which flattens the symbol frequency
distribution and badly misleads simple frequency matching: one glyph of a
frequent letter can be rarer than the only glyph of a rare letter.

Encryption replaces every letter by one of its homophones, chosen with
unequal (gamma-drawn) weights, so some glyphs are common and some are rare
even within the same letter.

Word dividers (spaces) are preserved and known to the decipherer, as they
are in many real undeciphered scripts.  That assumption is stated openly in
the README; removing it makes the problem substantially harder.

Cipher symbols are integers ``0 .. n_symbols-1``.  The space token in a
ciphertext is ``SPACE_TOKEN = -1``.
"""

from __future__ import annotations

import numpy as np

from .language import ALPHABET, SPACE, SPACE_INDEX

SPACE_TOKEN = -1
ALLOCATION_EXPONENT = 0.7


def estimate_allocation(n_symbols: int, letter_probs: np.ndarray,
                        exponent: float = ALLOCATION_EXPONENT) -> np.ndarray:
    """Glyphs-per-letter allocation proportional to ``letter_probs**exponent``.

    Every letter gets at least one glyph; the remainder is distributed by
    largest remainder.  The decipherer uses this same formula as its prior
    over how many glyphs each letter probably has, so it is shared code --
    it depends only on the known language statistics, not on the key.
    """
    n_letters = len(letter_probs)
    if n_symbols < n_letters:
        raise ValueError("need at least one symbol per letter")
    raw = letter_probs ** exponent
    raw = raw / raw.sum() * n_symbols
    allocation = np.maximum(1, np.floor(raw).astype(int))
    while allocation.sum() > n_symbols:
        candidates = np.flatnonzero(allocation > 1)
        idx = candidates[np.argmax(allocation[candidates] - raw[candidates])]
        allocation[idx] -= 1
    while allocation.sum() < n_symbols:
        idx = int(np.argmax(raw - allocation))
        allocation[idx] += 1
    return allocation


def capacity_cap(n_symbols: int, n_letters: int = len(ALPHABET)) -> int:
    """Decipherer's cap on glyphs per letter: at most 2.2x the average.

    This structural constraint (together with the distribution-matching
    penalty in the search objective) is what stops the mapping collapsing
    onto a handful of frequent letters, the classic degenerate optimum of
    homophonic decipherment.
    """
    return int(np.ceil(2.2 * n_symbols / n_letters))


class HomophonicCipher:
    """A seeded homophonic key: letter -> list of cipher symbol ids."""

    def __init__(self, n_symbols: int = 60, letter_probs: np.ndarray | None = None,
                 seed: int = 11, allocation: np.ndarray | None = None):
        rng = np.random.default_rng(seed)
        n_letters = len(ALPHABET)
        if allocation is None:
            if letter_probs is None:
                letter_probs = np.full(n_letters, 1.0 / n_letters)
            allocation = estimate_allocation(n_symbols, letter_probs)
        allocation = np.asarray(allocation, dtype=int)
        if allocation.shape != (n_letters,) or (allocation < 1).any():
            raise ValueError("allocation must give every letter >= 1 symbol")
        self.allocation = allocation
        self.n_symbols = int(allocation.sum())
        # Shuffle symbol ids so numbering leaks nothing about letters.
        permutation = rng.permutation(self.n_symbols)
        self.homophones: list[np.ndarray] = []
        self.weights: list[np.ndarray] = []
        self.true_mapping = np.zeros(self.n_symbols, dtype=np.int64)
        pos = 0
        for letter in range(n_letters):
            k = int(allocation[letter])
            symbols = np.sort(permutation[pos:pos + k])
            pos += k
            self.homophones.append(symbols)
            self.true_mapping[symbols] = letter
            weights = rng.gamma(shape=2.0, scale=1.0, size=k)
            self.weights.append(weights / weights.sum())

    @classmethod
    def uniform(cls, homophones_per_letter: int, seed: int = 11) -> "HomophonicCipher":
        """Cipher where every letter has exactly ``homophones_per_letter`` glyphs."""
        allocation = np.full(len(ALPHABET), homophones_per_letter, dtype=int)
        return cls(seed=seed, allocation=allocation)

    # ------------------------------------------------------------------ #
    def encrypt(self, text: str, seed: int = 0) -> np.ndarray:
        """Encrypt plaintext to an int array of symbol ids (space = -1)."""
        rng = np.random.default_rng(seed)
        out = np.empty(len(text), dtype=np.int64)
        for i, ch in enumerate(text):
            if ch == SPACE:
                out[i] = SPACE_TOKEN
            else:
                letter = ALPHABET.index(ch)
                out[i] = rng.choice(self.homophones[letter], p=self.weights[letter])
        return out

    @staticmethod
    def decrypt(ciphertext: np.ndarray, mapping: np.ndarray) -> str:
        """Decrypt with a candidate symbol->letter mapping."""
        chars = []
        for token in ciphertext:
            if token == SPACE_TOKEN:
                chars.append(SPACE)
            else:
                chars.append(ALPHABET[int(mapping[int(token)])])
        return "".join(chars)

    def decrypt_true(self, ciphertext: np.ndarray) -> str:
        return self.decrypt(ciphertext, self.true_mapping)


def symbol_counts(ciphertext: np.ndarray, n_symbols: int) -> np.ndarray:
    """Occurrence count of every cipher symbol (spaces excluded)."""
    tokens = ciphertext[ciphertext != SPACE_TOKEN]
    return np.bincount(tokens, minlength=n_symbols).astype(float)


def format_ciphertext(ciphertext: np.ndarray, max_chars: int = 160) -> str:
    """Human-readable ciphertext: glyph ids like <17>, spaces preserved."""
    pieces = []
    length = 0
    for token in ciphertext:
        piece = " " if token == SPACE_TOKEN else f"<{int(token):02d}>"
        pieces.append(piece)
        length += len(piece)
        if length >= max_chars:
            break
    return "".join(pieces)


__all__ = [
    "ALLOCATION_EXPONENT",
    "HomophonicCipher",
    "SPACE_TOKEN",
    "SPACE_INDEX",
    "capacity_cap",
    "estimate_allocation",
    "format_ciphertext",
    "symbol_counts",
]
