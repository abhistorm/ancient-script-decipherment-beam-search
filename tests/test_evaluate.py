import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.cipher import HomophonicCipher
from src.evaluate import (
    char_accuracy,
    confusion_matrix,
    evaluate_mapping,
    mapping_recovery,
    word_accuracy,
)
from src.language import ALPHABET, SyntheticLanguage
from src.lm import CharNGramLM


class TestEvaluate(unittest.TestCase):
    def test_char_accuracy_perfect(self):
        self.assertEqual(char_accuracy("kana ma", "kana ma"), 1.0)

    def test_char_accuracy_excludes_spaces(self):
        self.assertAlmostEqual(char_accuracy("kaxa ma", "kana ma"), 5 / 6)

    def test_char_accuracy_empty(self):
        self.assertEqual(char_accuracy("", ""), 0.0)

    def test_word_accuracy(self):
        self.assertAlmostEqual(word_accuracy("kana ma lo", "kana ma la"), 2 / 3)

    def test_word_accuracy_mismatched_counts_raise(self):
        with self.assertRaises(ValueError):
            word_accuracy("kana", "kana ma")

    def test_mapping_recovery(self):
        true = np.array([0, 1, 2, 3])
        mapping = np.array([0, 1, 9, 3])
        result = mapping_recovery(mapping, true, np.array([10.0, 1, 1, 1]))
        self.assertAlmostEqual(result["symbol_recovery"], 0.75)
        self.assertAlmostEqual(result["token_weighted_recovery"], 12 / 13)

    def test_confusion_matrix_diagonal_for_perfect(self):
        text = "kana ma lo"
        matrix = confusion_matrix(text, text)
        self.assertEqual(matrix.sum(), len(text) - text.count(" "))
        self.assertAlmostEqual(np.trace(matrix), matrix.sum())

    def test_confusion_matrix_off_diagonal(self):
        matrix = confusion_matrix("kaka", "kana")
        self.assertEqual(matrix[ALPHABET.index("n"), ALPHABET.index("k")], 1)

    def test_evaluate_mapping_true_key_is_perfect(self):
        lang = SyntheticLanguage(seed=7)
        lm = CharNGramLM().train(lang.corpus(20000, seed=101))
        cipher = HomophonicCipher(60, letter_probs=lm.letter_probs, seed=11)
        heldout = lang.corpus(2000, seed=303)
        heldout_ct = cipher.encrypt(heldout, seed=505)
        counts = np.ones(60)
        metrics = evaluate_mapping(cipher.true_mapping, cipher, heldout_ct,
                                   heldout, counts)
        self.assertEqual(metrics["char_accuracy"], 1.0)
        self.assertEqual(metrics["word_accuracy"], 1.0)
        self.assertEqual(metrics["symbol_recovery"], 1.0)


if __name__ == "__main__":
    unittest.main()
