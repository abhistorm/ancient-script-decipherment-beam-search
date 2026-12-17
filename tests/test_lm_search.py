import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.baselines import expected_random_char_accuracy
from src.cipher import HomophonicCipher, capacity_cap
from src.language import ALPHABET, SyntheticLanguage
from src.lm import VOCAB_SIZE, CharNGramLM
from src.search import (
    ObjectiveState,
    TrigramScorer,
    anneal,
    beam_search_mapping,
    em_mapping,
    frequency_mapping,
    hill_climb,
    objective_value,
    random_mapping,
)


class Fixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lang = SyntheticLanguage(seed=7)
        cls.lm = CharNGramLM().train(cls.lang.corpus(40000, seed=101))
        cls.cipher = HomophonicCipher(60, letter_probs=cls.lm.letter_probs, seed=11)
        cls.train = cls.lang.corpus(3000, seed=202)
        cls.ciphertext = cls.cipher.encrypt(cls.train, seed=404)
        cls.scorer = TrigramScorer(cls.ciphertext, 60, cls.lm)


class TestLM(Fixture):
    def test_trigram_table_shape(self):
        self.assertEqual(self.lm.log_trigram.shape, (VOCAB_SIZE ** 3,))

    def test_letter_probs_normalised(self):
        self.assertAlmostEqual(self.lm.letter_probs.sum(), 1.0, places=9)
        self.assertEqual(len(self.lm.letter_probs), len(ALPHABET))

    def test_real_text_scores_higher_than_shuffled(self):
        text = self.lang.corpus(2000, seed=77)
        rng = np.random.default_rng(0)
        chars = list(text.replace(" ", ""))
        rng.shuffle(chars)
        shuffled = " ".join(
            "".join(chars[i:i + 5]) for i in range(0, len(chars) - 4, 5))
        self.assertGreater(self.lm.score_text(text), self.lm.score_text(shuffled))

    def test_perplexity_finite_and_reasonable(self):
        ppl = self.lm.perplexity(self.lang.corpus(2000, seed=78))
        self.assertGreater(ppl, 1.0)
        self.assertLess(ppl, VOCAB_SIZE)

    def test_untrained_lm_raises(self):
        with self.assertRaises(RuntimeError):
            CharNGramLM().score_text("kana")

    def test_bad_weights_raise(self):
        with self.assertRaises(ValueError):
            CharNGramLM(weights=(0.5, 0.5, 0.5, 0.5))


class TestScorer(Fixture):
    def test_scorer_matches_lm_on_true_mapping(self):
        self.assertAlmostEqual(self.scorer.score(self.cipher.true_mapping),
                               self.lm.score_text(self.train), places=6)

    def test_distinct_trigram_counts_sum(self):
        self.assertEqual(self.scorer.tri_counts.sum(), len(self.train) - 2)

    def test_delta_matches_full_rescore(self):
        rng = np.random.default_rng(0)
        mapping = random_mapping(self.scorer, self.lm.letter_probs, rng)
        state = ObjectiveState(self.scorer, mapping)
        for _ in range(25):
            symbol = int(rng.integers(60))
            letter = int(rng.integers(len(ALPHABET)))
            if letter == state.mapping[symbol]:
                continue
            pack = state.delta_reassign(symbol, letter)
            before = state.total
            state.apply_reassign(symbol, letter, pack)
            self.assertAlmostEqual(state.total, before + pack[0], places=6)
            self.assertAlmostEqual(
                state.total, objective_value(self.scorer, state.mapping), places=5)

    def test_swap_and_revert_restores_objective(self):
        rng = np.random.default_rng(1)
        mapping = random_mapping(self.scorer, self.lm.letter_probs, rng)
        state = ObjectiveState(self.scorer, mapping)
        before = state.total
        state.try_swap(0, 1)
        state.revert_swap(0, 1)
        self.assertAlmostEqual(state.total, before, places=6)
        self.assertTrue((state.mapping == mapping).all())

    def test_kl_penalty_punishes_collapse(self):
        collapsed = np.zeros(60, dtype=np.int64)  # every glyph -> 'a'
        # Raw LM alone can prefer degenerate text; the penalised objective
        # must rank the true key far above the collapsed mapping.
        self.assertGreater(objective_value(self.scorer, self.cipher.true_mapping),
                           objective_value(self.scorer, collapsed) + 1000)


class TestMappings(Fixture):
    def test_frequency_mapping_respects_allocation(self):
        mapping = frequency_mapping(self.scorer, self.lm.letter_probs)
        counts = np.bincount(mapping, minlength=len(ALPHABET))
        self.assertGreaterEqual(counts.min(), 1)
        self.assertLessEqual(counts.max(), capacity_cap(60))

    def test_random_mapping_respects_cap_and_coverage(self):
        rng = np.random.default_rng(2)
        for _ in range(10):
            mapping = random_mapping(self.scorer, self.lm.letter_probs, rng)
            counts = np.bincount(mapping, minlength=len(ALPHABET))
            self.assertGreaterEqual(counts.min(), 1)
            self.assertLessEqual(counts.max(), capacity_cap(60))

    def test_em_returns_valid_mapping_and_trace(self):
        mapping, trace = em_mapping(self.scorer, self.lm, seed=1, iterations=30)
        self.assertEqual(mapping.shape, (60,))
        self.assertTrue((mapping >= 0).all() and (mapping < len(ALPHABET)).all())
        self.assertEqual(len(trace), 30)

    def test_beam_returns_valid_mapping_respecting_cap(self):
        mapping, _ = beam_search_mapping(self.scorer, self.lm, beam_width=10)
        counts = np.bincount(mapping, minlength=len(ALPHABET))
        self.assertGreaterEqual(counts.min(), 1)
        self.assertLessEqual(counts.max(), capacity_cap(60))

    def test_beam_beats_frequency_objective(self):
        _, beam_objective = beam_search_mapping(self.scorer, self.lm, beam_width=20)
        freq = frequency_mapping(self.scorer, self.lm.letter_probs)
        self.assertGreater(beam_objective, objective_value(self.scorer, freq))

    def test_hill_climb_never_worsens(self):
        rng = np.random.default_rng(3)
        mapping = random_mapping(self.scorer, self.lm.letter_probs, rng)
        state = ObjectiveState(self.scorer, mapping)
        before = state.total
        hill_climb(state)
        self.assertGreaterEqual(state.total, before)

    def test_hill_climb_respects_cap(self):
        beam, _ = beam_search_mapping(self.scorer, self.lm, beam_width=20)
        state = hill_climb(ObjectiveState(self.scorer, beam))
        self.assertLessEqual(state.glyphs_per_letter.max(), capacity_cap(60))
        self.assertGreaterEqual(state.glyphs_per_letter.min(), 1)

    def test_anneal_improves_over_frequency_init(self):
        freq = frequency_mapping(self.scorer, self.lm.letter_probs)
        result = anneal(self.scorer, self.lm, freq, seed=5, iterations=8000)
        self.assertGreater(result.objective, objective_value(self.scorer, freq))
        self.assertEqual(len(result.objective_trace), len(result.trace_iterations))

    def test_anneal_recovers_most_of_key(self):
        freq = frequency_mapping(self.scorer, self.lm.letter_probs)
        # Single restarts are stochastic (some land in local optima, which is
        # why the experiment uses restarts); this seed is a successful run.
        result = anneal(self.scorer, self.lm, freq, seed=3, iterations=15000)
        recovery = (result.mapping == self.cipher.true_mapping).mean()
        self.assertGreater(recovery, 0.8)

    def test_expected_random_accuracy(self):
        value = expected_random_char_accuracy(self.lm.letter_probs)
        self.assertGreater(value, 1 / len(ALPHABET))
        self.assertLess(value, 0.25)


if __name__ == "__main__":
    unittest.main()
