"""Evaluation of a recovered mapping against the (held-out) truth.

The mapping is learned on one ciphertext and evaluated on a separate
held-out ciphertext encrypted with the same key, so the numbers measure
genuine decipherment rather than overfitting to the training inscription.
"""

from __future__ import annotations

import numpy as np

from .cipher import SPACE_TOKEN, HomophonicCipher
from .language import ALPHABET


def char_accuracy(decoded: str, truth: str) -> float:
    """Fraction of letters decoded correctly (spaces excluded)."""
    pairs = [(d, t) for d, t in zip(decoded, truth) if t != " "]
    if not pairs:
        return 0.0
    return sum(d == t for d, t in pairs) / len(pairs)


def word_accuracy(decoded: str, truth: str) -> float:
    """Fraction of words decoded exactly correctly."""
    decoded_words = decoded.split(" ")
    truth_words = truth.split(" ")
    if len(decoded_words) != len(truth_words) or not truth_words:
        raise ValueError("decoded and truth must have the same word count")
    return sum(d == t for d, t in zip(decoded_words, truth_words)) / len(truth_words)


def mapping_recovery(mapping: np.ndarray, true_mapping: np.ndarray,
                     symbol_counts: np.ndarray | None = None) -> dict:
    """How much of the key was recovered.

    ``symbol_recovery`` is the plain fraction of glyphs assigned their true
    letter; ``token_weighted_recovery`` weights glyphs by how often they
    occur in the training ciphertext, which is what actually drives text
    accuracy (a wrong rare glyph costs almost nothing).
    """
    correct = mapping == true_mapping
    result = {"symbol_recovery": float(correct.mean())}
    if symbol_counts is not None and symbol_counts.sum() > 0:
        result["token_weighted_recovery"] = float(
            (correct * symbol_counts).sum() / symbol_counts.sum()
        )
    return result


def confusion_matrix(decoded: str, truth: str) -> np.ndarray:
    """Token-weighted true-letter (rows) x decoded-letter (cols) counts."""
    index = {ch: i for i, ch in enumerate(ALPHABET)}
    matrix = np.zeros((len(ALPHABET), len(ALPHABET)), dtype=float)
    for d, t in zip(decoded, truth):
        if t != " ":
            matrix[index[t], index[d]] += 1
    return matrix


def evaluate_mapping(mapping: np.ndarray, cipher: HomophonicCipher,
                     heldout_ciphertext: np.ndarray, heldout_plaintext: str,
                     train_symbol_counts: np.ndarray) -> dict:
    decoded = HomophonicCipher.decrypt(heldout_ciphertext, mapping)
    metrics = {
        "char_accuracy": round(char_accuracy(decoded, heldout_plaintext), 4),
        "word_accuracy": round(word_accuracy(decoded, heldout_plaintext), 4),
    }
    recovery = mapping_recovery(mapping, cipher.true_mapping, train_symbol_counts)
    metrics.update({k: round(v, 4) for k, v in recovery.items()})
    return metrics
