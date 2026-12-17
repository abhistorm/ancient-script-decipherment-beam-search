import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cipher import (
    SPACE_TOKEN,
    HomophonicCipher,
    capacity_cap,
    estimate_allocation,
    format_ciphertext,
    symbol_counts,
)
from src.language import (
    ALPHABET,
    SyntheticLanguage,
    indices_to_text,
    letter_frequencies,
    text_to_indices,
)


class TestLanguage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lang = SyntheticLanguage(seed=7)

    def test_alphabet_size(self):
        self.assertEqual(len(ALPHABET), 20)
        self.assertEqual(len(set(ALPHABET)), 20)

    def test_vocabulary_size_and_uniqueness(self):
        words = self.lang.all_words()
        self.assertEqual(self.lang.vocabulary_size, 900)
        self.assertEqual(len(words), len(set(words)))

    def test_vocabulary_uses_only_alphabet(self):
        for word in self.lang.all_words():
            self.assertTrue(set(word) <= set(ALPHABET))

    def test_function_words_are_short(self):
        for word in self.lang.vocab["func"]:
            self.assertLessEqual(len(word), 4)

    def test_corpus_length_and_charset(self):
        text = self.lang.corpus(2000, seed=1)
        self.assertGreaterEqual(len(text), 2000)
        self.assertTrue(set(text) <= set(ALPHABET + " "))

    def test_corpus_is_reproducible(self):
        self.assertEqual(self.lang.corpus(500, seed=42),
                         self.lang.corpus(500, seed=42))

    def test_corpus_differs_by_seed(self):
        self.assertNotEqual(self.lang.corpus(500, seed=42),
                            self.lang.corpus(500, seed=43))

    def test_letter_frequencies_sum_to_one_and_are_skewed(self):
        freqs = letter_frequencies(self.lang.corpus(20000, seed=5))
        self.assertAlmostEqual(freqs.sum(), 1.0, places=9)
        self.assertGreater(freqs.max(), 3 * freqs.min())

    def test_index_roundtrip(self):
        text = self.lang.corpus(300, seed=9)
        self.assertEqual(indices_to_text(text_to_indices(text)), text)

    def test_sentence_has_words(self):
        rng = np.random.default_rng(0)
        self.assertGreaterEqual(len(self.lang.sentence(rng).split()), 2)


class TestCipher(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lang = SyntheticLanguage(seed=7)
        cls.probs = letter_frequencies(cls.lang.corpus(40000, seed=101))

    def test_allocation_sums_and_minimum(self):
        for n in (20, 40, 60, 90, 120):
            allocation = estimate_allocation(n, self.probs)
            self.assertEqual(allocation.sum(), n)
            self.assertGreaterEqual(allocation.min(), 1)

    def test_allocation_favours_frequent_letters(self):
        allocation = estimate_allocation(60, self.probs)
        most_frequent = int(np.argmax(self.probs))
        least_frequent = int(np.argmin(self.probs))
        self.assertGreater(allocation[most_frequent], allocation[least_frequent])

    def test_allocation_rejects_too_few_symbols(self):
        with self.assertRaises(ValueError):
            estimate_allocation(10, self.probs)

    def test_capacity_cap(self):
        self.assertEqual(capacity_cap(60), 7)
        self.assertEqual(capacity_cap(20), 3)
        self.assertGreaterEqual(capacity_cap(120), 120 // 20)

    def test_true_mapping_matches_homophones(self):
        cipher = HomophonicCipher(60, letter_probs=self.probs, seed=11)
        for letter, symbols in enumerate(cipher.homophones):
            for symbol in symbols:
                self.assertEqual(cipher.true_mapping[symbol], letter)

    def test_all_symbols_assigned_exactly_once(self):
        cipher = HomophonicCipher(60, letter_probs=self.probs, seed=11)
        all_symbols = np.concatenate(cipher.homophones)
        self.assertEqual(sorted(all_symbols.tolist()), list(range(60)))

    def test_encrypt_decrypt_roundtrip(self):
        cipher = HomophonicCipher(60, letter_probs=self.probs, seed=11)
        text = self.lang.corpus(1000, seed=3)
        ciphertext = cipher.encrypt(text, seed=4)
        self.assertEqual(cipher.decrypt_true(ciphertext), text)

    def test_spaces_preserved(self):
        cipher = HomophonicCipher(40, letter_probs=self.probs, seed=2)
        text = self.lang.corpus(500, seed=3)
        ciphertext = cipher.encrypt(text, seed=4)
        self.assertEqual((ciphertext == SPACE_TOKEN).sum(), text.count(" "))

    def test_encryption_is_homophonic(self):
        # The same letter should surface as more than one glyph.
        cipher = HomophonicCipher(60, letter_probs=self.probs, seed=11)
        text = "a" * 500
        ciphertext = cipher.encrypt(text, seed=1)
        self.assertGreater(len(set(ciphertext.tolist())), 1)

    def test_uniform_cipher(self):
        cipher = HomophonicCipher.uniform(3, seed=5)
        self.assertEqual(cipher.n_symbols, 60)
        self.assertTrue((cipher.allocation == 3).all())

    def test_symbol_counts(self):
        cipher = HomophonicCipher(40, letter_probs=self.probs, seed=2)
        text = self.lang.corpus(800, seed=3)
        ciphertext = cipher.encrypt(text, seed=4)
        counts = symbol_counts(ciphertext, cipher.n_symbols)
        self.assertEqual(counts.sum(), len(text) - text.count(" "))

    def test_format_ciphertext(self):
        rendered = format_ciphertext(np.array([3, SPACE_TOKEN, 17]), max_chars=100)
        self.assertEqual(rendered, "<03> <17>")


if __name__ == "__main__":
    unittest.main()
