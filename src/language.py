"""Synthetic plaintext language used as the 'known language' behind the script.

The decipherment setting modelled here is the classic one: the underlying
language is known well enough to build a character language model from a
reference corpus, but the writing system (the cipher) is completely unknown.

The language itself is invented and fully synthetic:

* a 20-letter alphabet (5 vowels + 15 consonants),
* words built from CV syllables with phonotactic weights, so letter
  statistics are strongly non-uniform (vowels alternate with consonants,
  some consonants are common onsets, codas are restricted, ...),
* a vocabulary split into word classes (function / noun / verb / adjective /
  adverb) with Zipf-distributed frequencies inside each class,
* sentences generated from a small set of grammar templates over those
  classes, which creates realistic word-order and word-length patterns.

Everything is seeded, so corpora are exactly reproducible.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

VOWELS = "aeiou"
CONSONANTS = "bcdfgklmnprstvw"
ALPHABET = VOWELS + CONSONANTS  # 20 letters, indices 0..19
SPACE = " "
# The LM alphabet appends the (known) word divider as the final symbol.
LM_ALPHABET = ALPHABET + SPACE
SPACE_INDEX = len(ALPHABET)

# Phonotactic weights (unnormalised).  Deliberately skewed: a real language
# never uses its letters uniformly, and that skew is what decipherment uses.
_VOWEL_W = np.array([0.34, 0.26, 0.18, 0.13, 0.09])
_ONSET_W = np.array(
    [0.10, 0.05, 0.07, 0.04, 0.05, 0.09, 0.11, 0.10, 0.09, 0.06,
     0.08, 0.07, 0.11, 0.03, 0.04]
)  # aligned with CONSONANTS
_CODA_LETTERS = "lmnrstk"
_CODA_W = np.array([0.20, 0.18, 0.16, 0.14, 0.16, 0.10, 0.06])

WORD_CLASSES = ("func", "noun", "verb", "adj", "adv")
_CLASS_SIZES = {"func": 40, "noun": 350, "verb": 250, "adj": 160, "adv": 100}
# (min_syllables, max_syllables) per class: function words are short.
_CLASS_SYLLABLES = {
    "func": (1, 1),
    "noun": (2, 4),
    "verb": (2, 3),
    "adj": (2, 3),
    "adv": (2, 3),
}
# Grammar templates over word classes, with sampling weights.
_TEMPLATES = [
    (("func", "noun", "verb"), 3.0),
    (("func", "adj", "noun", "verb"), 2.5),
    (("func", "noun", "verb", "func", "noun"), 3.0),
    (("noun", "verb", "adv"), 1.5),
    (("func", "noun", "verb", "adv"), 2.0),
    (("adj", "noun", "verb", "func", "adj", "noun"), 1.5),
    (("func", "noun", "adv", "verb", "func", "noun"), 1.5),
    (("noun", "verb"), 1.0),
    (("func", "noun", "verb", "func", "noun", "adv"), 1.5),
    (("adv", "func", "noun", "verb"), 1.0),
]


def _normalise(weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=float)
    return weights / weights.sum()


@dataclass
class SyntheticLanguage:
    """A seeded synthetic language: vocabulary + grammar + corpus sampler."""

    seed: int = 7
    vocab: dict[str, list[str]] = field(default_factory=dict)
    _class_probs: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        rng = np.random.default_rng(self.seed)
        if not self.vocab:
            self.vocab = self._build_vocabulary(rng)
        for cls, words in self.vocab.items():
            ranks = np.arange(1, len(words) + 1, dtype=float)
            # Zipf-like frequencies; the rank order is shuffled relative to
            # word form so frequency carries no information about spelling.
            probs = 1.0 / (ranks + 2.0) ** 1.05
            rng.shuffle(probs)
            self._class_probs[cls] = _normalise(probs)

    # ------------------------------------------------------------------ #
    # Vocabulary construction
    # ------------------------------------------------------------------ #
    def _syllable(self, rng: np.random.Generator, allow_coda: bool = True) -> str:
        onset = CONSONANTS[rng.choice(len(CONSONANTS), p=_normalise(_ONSET_W))]
        vowel = VOWELS[rng.choice(len(VOWELS), p=_normalise(_VOWEL_W))]
        syllable = onset + vowel
        if allow_coda and rng.random() < 0.22:
            syllable += _CODA_LETTERS[rng.choice(len(_CODA_LETTERS), p=_normalise(_CODA_W))]
        return syllable

    def _word(self, rng: np.random.Generator, cls: str) -> str:
        lo, hi = _CLASS_SYLLABLES[cls]
        n_syllables = int(rng.integers(lo, hi + 1))
        return "".join(
            self._syllable(rng, allow_coda=(i == n_syllables - 1))
            for i in range(n_syllables)
        )

    def _build_vocabulary(self, rng: np.random.Generator) -> dict[str, list[str]]:
        vocab: dict[str, list[str]] = {}
        seen: set[str] = set()
        for cls in WORD_CLASSES:
            words: list[str] = []
            attempts = 0
            while len(words) < _CLASS_SIZES[cls] and attempts < 100_000:
                attempts += 1
                word = self._word(rng, cls)
                if word not in seen:
                    seen.add(word)
                    words.append(word)
            vocab[cls] = words
        return vocab

    # ------------------------------------------------------------------ #
    # Corpus generation
    # ------------------------------------------------------------------ #
    def sentence(self, rng: np.random.Generator) -> str:
        template_weights = _normalise(np.array([w for _, w in _TEMPLATES]))
        template = _TEMPLATES[rng.choice(len(_TEMPLATES), p=template_weights)][0]
        words = []
        for cls in template:
            idx = rng.choice(len(self.vocab[cls]), p=self._class_probs[cls])
            words.append(self.vocab[cls][idx])
        return " ".join(words)

    def corpus(self, n_chars: int, seed: int) -> str:
        """Generate at least ``n_chars`` characters of text (whole sentences)."""
        rng = np.random.default_rng(seed)
        pieces: list[str] = []
        total = 0
        while total < n_chars:
            sent = self.sentence(rng)
            pieces.append(sent)
            total += len(sent) + 1
        return " ".join(pieces)

    # ------------------------------------------------------------------ #
    # Statistics helpers
    # ------------------------------------------------------------------ #
    @property
    def vocabulary_size(self) -> int:
        return sum(len(words) for words in self.vocab.values())

    def all_words(self) -> list[str]:
        return [word for cls in WORD_CLASSES for word in self.vocab[cls]]


def text_to_indices(text: str) -> np.ndarray:
    """Map plaintext (letters + spaces) to LM-alphabet indices."""
    lookup = {ch: i for i, ch in enumerate(LM_ALPHABET)}
    return np.array([lookup[ch] for ch in text], dtype=np.int64)


def indices_to_text(indices) -> str:
    return "".join(LM_ALPHABET[int(i)] for i in indices)


def letter_frequencies(text: str) -> np.ndarray:
    """Relative frequency of each of the 20 letters (spaces excluded)."""
    counts = np.zeros(len(ALPHABET), dtype=float)
    for ch in text:
        if ch != SPACE:
            counts[ALPHABET.index(ch)] += 1
    total = counts.sum()
    return counts / total if total else counts
