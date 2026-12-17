"""Baselines the search methods are compared against."""

from __future__ import annotations

import numpy as np

from .search import TrigramScorer, frequency_mapping, random_mapping


def frequency_baseline(scorer: TrigramScorer, letter_probs: np.ndarray) -> np.ndarray:
    """Frequency-rank matching generalised to homophonic ciphers.

    Glyphs ranked by observed frequency are matched to letter slots ranked
    by expected per-glyph frequency (see ``search.frequency_mapping``).
    Homophony flattens glyph frequencies, so this baseline is easily fooled
    -- exactly the failure the LM-guided search is meant to fix.
    """
    return frequency_mapping(scorer, letter_probs)


def random_baseline(scorer: TrigramScorer, letter_probs: np.ndarray,
                    seed: int = 0) -> np.ndarray:
    """Random cap-respecting mapping (chance-level reference)."""
    rng = np.random.default_rng(seed)
    return random_mapping(scorer, letter_probs, rng)


def expected_random_char_accuracy(letter_probs: np.ndarray) -> float:
    """Analytic char accuracy of a frequency-drawn random mapping: sum(p^2)."""
    return float((letter_probs ** 2).sum())
