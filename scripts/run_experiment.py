#!/usr/bin/env python3
"""Run the full decipherment experiment and write results + figures.

Outputs:
  results/results.json   -- every number quoted in the README
  docs/images/*.png      -- figures rendered from the actual run data

Everything is seeded; rerunning reproduces the same numbers (timings aside).
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.baselines import expected_random_char_accuracy, frequency_baseline, random_baseline
from src.cipher import HomophonicCipher, capacity_cap, format_ciphertext
from src.evaluate import confusion_matrix, evaluate_mapping
from src.language import ALPHABET, SyntheticLanguage
from src.lm import CharNGramLM
from src.search import (
    ObjectiveState,
    TrigramScorer,
    anneal_with_restarts,
    beam_search_mapping,
    em_mapping,
    hill_climb,
    objective_value,
)

# ---------------------------------------------------------------------- #
# Configuration (all seeds fixed)
# ---------------------------------------------------------------------- #
LANGUAGE_SEED = 7
REFERENCE_CHARS = 80_000
REFERENCE_SEED = 101
MAIN_SYMBOLS = 60
MAIN_TRAIN_CHARS = 3_000
HELDOUT_CHARS = 4_000
CORPUS_SIZES = [400, 700, 1_000, 1_500, 2_200, 3_000]
SYMBOL_COUNTS = [20, 40, 60, 90, 120]
HOMOPHONY_TRAIN_CHARS = 2_000
# Two independent inscription/key seeds per scaling point.
SCALING_SEEDS = [
    {"train": 202, "heldout": 303, "cipher": 11, "encrypt_train": 404, "encrypt_heldout": 505},
    {"train": 707, "heldout": 808, "cipher": 23, "encrypt_train": 909, "encrypt_heldout": 111},
]


def build_inscription(lang, lm, n_symbols, train_chars, seeds):
    cipher = HomophonicCipher(n_symbols, letter_probs=lm.letter_probs,
                              seed=seeds["cipher"])
    train_text = lang.corpus(train_chars, seed=seeds["train"])
    heldout_text = lang.corpus(HELDOUT_CHARS, seed=seeds["heldout"])
    train_ct = cipher.encrypt(train_text, seed=seeds["encrypt_train"])
    heldout_ct = cipher.encrypt(heldout_text, seed=seeds["encrypt_heldout"])
    scorer = TrigramScorer(train_ct, cipher.n_symbols, lm)
    return cipher, train_text, heldout_text, train_ct, heldout_ct, scorer


def decipher_annealing(lang, lm, n_symbols, train_chars, seeds,
                       restarts=4, iterations=15_000):
    cipher, _, heldout_text, _, heldout_ct, scorer = build_inscription(
        lang, lm, n_symbols, train_chars, seeds)
    best, _ = anneal_with_restarts(scorer, lm, seed=seeds["cipher"],
                                   restarts=restarts, iterations=iterations)
    metrics = evaluate_mapping(best.mapping, cipher, heldout_ct, heldout_text,
                               scorer.symbol_counts)
    freq = frequency_baseline(scorer, lm.letter_probs)
    freq_metrics = evaluate_mapping(freq, cipher, heldout_ct, heldout_text,
                                    scorer.symbol_counts)
    return metrics, freq_metrics


def main() -> None:
    started = time.time()
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "docs" / "images").mkdir(parents=True, exist_ok=True)

    lang = SyntheticLanguage(seed=LANGUAGE_SEED)
    reference = lang.corpus(REFERENCE_CHARS, seed=REFERENCE_SEED)
    lm = CharNGramLM().train(reference)
    lm_heldout = lang.corpus(HELDOUT_CHARS, seed=999)

    results: dict = {
        "config": {
            "language_seed": LANGUAGE_SEED,
            "vocabulary_size": lang.vocabulary_size,
            "alphabet": ALPHABET,
            "reference_corpus_chars": len(reference),
            "main_n_symbols": MAIN_SYMBOLS,
            "main_train_chars_requested": MAIN_TRAIN_CHARS,
            "heldout_chars_requested": HELDOUT_CHARS,
            "glyph_cap_main": capacity_cap(MAIN_SYMBOLS),
            "lm_heldout_perplexity": round(lm.perplexity(lm_heldout), 4),
            "expected_random_char_accuracy": round(
                expected_random_char_accuracy(lm.letter_probs), 4),
        }
    }

    # ------------------------------------------------------------------ #
    # Main setting: method comparison
    # ------------------------------------------------------------------ #
    seeds = SCALING_SEEDS[0]
    cipher, train_text, heldout_text, train_ct, heldout_ct, scorer = build_inscription(
        lang, lm, MAIN_SYMBOLS, MAIN_TRAIN_CHARS, seeds)
    results["config"]["main_train_chars_actual"] = len(train_text)
    results["config"]["main_allocation_glyphs_per_letter"] = {
        ch: int(cipher.allocation[i]) for i, ch in enumerate(ALPHABET)
    }
    results["true_key_objective"] = round(objective_value(scorer, cipher.true_mapping), 2)
    results["true_key_lm_score"] = round(scorer.score(cipher.true_mapping), 2)

    methods: dict[str, dict] = {}

    def record(name, mapping):
        metrics = evaluate_mapping(mapping, cipher, heldout_ct, heldout_text,
                                   scorer.symbol_counts)
        metrics["objective"] = round(objective_value(scorer, mapping), 2)
        methods[name] = metrics
        print(f"  {name:22s} char={metrics['char_accuracy']:.4f} "
              f"word={metrics['word_accuracy']:.4f} "
              f"symbol_recovery={metrics['symbol_recovery']:.4f} "
              f"objective={metrics['objective']:.1f}")
        return metrics

    print("Main setting: 60 glyphs, 3000-char inscription")
    record("frequency_baseline", frequency_baseline(scorer, lm.letter_probs))
    record("random_baseline", random_baseline(scorer, lm.letter_probs, seed=3))
    em, em_trace = em_mapping(scorer, lm, seed=1)
    record("em", em)
    beam, _ = beam_search_mapping(scorer, lm, beam_width=40)
    record("beam_search", beam)
    beam_polished = hill_climb(ObjectiveState(scorer, beam))
    record("beam_plus_hill_climb", beam_polished.mapping)

    best, restarts = anneal_with_restarts(
        scorer, lm, seed=2, restarts=6, iterations=25_000, extra_inits=[em, beam])
    record("annealing_restarts", best.mapping)
    restart_metrics = [
        evaluate_mapping(r.mapping, cipher, heldout_ct, heldout_text,
                         scorer.symbol_counts)
        for r in restarts
    ]
    results["annealing_restarts"] = {
        "n_restarts": len(restarts),
        "iterations_per_restart": 25_000,
        "restart_char_accuracies": [m["char_accuracy"] for m in restart_metrics],
        "restart_objectives": [round(r.objective, 2) for r in restarts],
        "success_rate_char_acc_above_0.9": round(
            float(np.mean([m["char_accuracy"] > 0.9 for m in restart_metrics])), 4),
    }
    results["methods_main"] = methods
    results["em_trace_expected_bigram_loglik_per_token"] = [round(x, 4) for x in em_trace]

    decoded = HomophonicCipher.decrypt(train_ct, best.mapping)
    results["example"] = {
        "ciphertext_glyph_ids": format_ciphertext(train_ct, max_chars=220),
        "decoded": decoded[:160],
        "true_plaintext": train_text[:160],
    }

    # ------------------------------------------------------------------ #
    # Scaling: inscription size (60 glyphs) and glyph count (2000 chars)
    # ------------------------------------------------------------------ #
    print("Scaling: inscription size")
    corpus_scaling = []
    for size in CORPUS_SIZES:
        per_seed = []
        for seed_set in SCALING_SEEDS:
            metrics, freq_metrics = decipher_annealing(
                lang, lm, MAIN_SYMBOLS, size, seed_set)
            per_seed.append({"annealing": metrics, "frequency": freq_metrics})
        entry = {
            "train_chars_requested": size,
            "mean_char_accuracy": round(float(np.mean(
                [s["annealing"]["char_accuracy"] for s in per_seed])), 4),
            "mean_word_accuracy": round(float(np.mean(
                [s["annealing"]["word_accuracy"] for s in per_seed])), 4),
            "mean_symbol_recovery": round(float(np.mean(
                [s["annealing"]["symbol_recovery"] for s in per_seed])), 4),
            "mean_frequency_char_accuracy": round(float(np.mean(
                [s["frequency"]["char_accuracy"] for s in per_seed])), 4),
            "per_seed": per_seed,
        }
        corpus_scaling.append(entry)
        print(f"  chars={size:5d} char={entry['mean_char_accuracy']:.4f} "
              f"word={entry['mean_word_accuracy']:.4f}")
    results["corpus_scaling_60_glyphs"] = corpus_scaling

    print("Scaling: glyph count")
    homophony_scaling = []
    for n_symbols in SYMBOL_COUNTS:
        per_seed = []
        for seed_set in SCALING_SEEDS:
            metrics, freq_metrics = decipher_annealing(
                lang, lm, n_symbols, HOMOPHONY_TRAIN_CHARS, seed_set)
            per_seed.append({"annealing": metrics, "frequency": freq_metrics})
        entry = {
            "n_symbols": n_symbols,
            "train_chars_requested": HOMOPHONY_TRAIN_CHARS,
            "mean_char_accuracy": round(float(np.mean(
                [s["annealing"]["char_accuracy"] for s in per_seed])), 4),
            "mean_word_accuracy": round(float(np.mean(
                [s["annealing"]["word_accuracy"] for s in per_seed])), 4),
            "mean_symbol_recovery": round(float(np.mean(
                [s["annealing"]["symbol_recovery"] for s in per_seed])), 4),
            "mean_frequency_char_accuracy": round(float(np.mean(
                [s["frequency"]["char_accuracy"] for s in per_seed])), 4),
            "per_seed": per_seed,
        }
        homophony_scaling.append(entry)
        print(f"  glyphs={n_symbols:4d} char={entry['mean_char_accuracy']:.4f} "
              f"word={entry['mean_word_accuracy']:.4f}")
    results["homophony_scaling_2000_chars"] = homophony_scaling

    results["runtime_seconds"] = round(time.time() - started, 1)

    with open(ROOT / "results" / "results.json", "w") as fh:
        json.dump(results, fh, indent=2)
    print(f"Wrote results/results.json in {results['runtime_seconds']}s")

    make_figures(results, restarts, cipher, heldout_ct, heldout_text, best.mapping)
    print("Wrote docs/images/*.png")


def make_figures(results, restarts, cipher, heldout_ct, heldout_text, best_mapping):
    plt.rcParams.update({"figure.dpi": 140, "axes.grid": True,
                         "grid.alpha": 0.3, "font.size": 10})
    images = ROOT / "docs" / "images"

    # 1. Accuracy vs inscription size.
    scaling = results["corpus_scaling_60_glyphs"]
    sizes = [e["train_chars_requested"] for e in scaling]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for entry in scaling:
        for seed_result in entry["per_seed"]:
            ax.plot(entry["train_chars_requested"],
                    seed_result["annealing"]["char_accuracy"],
                    "o", color="#4c78a8", alpha=0.35, markersize=5)
    ax.plot(sizes, [e["mean_char_accuracy"] for e in scaling],
            "o-", color="#4c78a8", lw=2, label="Annealing char accuracy (mean of 2 seeds)")
    ax.plot(sizes, [e["mean_word_accuracy"] for e in scaling],
            "s-", color="#f58518", lw=2, label="Annealing word accuracy (mean)")
    ax.plot(sizes, [e["mean_frequency_char_accuracy"] for e in scaling],
            "^--", color="#bab0ac", lw=1.5, label="Frequency baseline char accuracy")
    ax.set_xlabel("Inscription size (characters, 60 glyphs)")
    ax.set_ylabel("Held-out accuracy")
    ax.set_ylim(-0.03, 1.05)
    ax.set_title("Decipherment accuracy vs inscription size")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(images / "accuracy_vs_corpus_size.png")
    plt.close(fig)

    # 2. Accuracy vs glyph count.
    scaling = results["homophony_scaling_2000_chars"]
    counts = [e["n_symbols"] for e in scaling]
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for entry in scaling:
        for seed_result in entry["per_seed"]:
            ax.plot(entry["n_symbols"], seed_result["annealing"]["char_accuracy"],
                    "o", color="#54a24b", alpha=0.35, markersize=5)
    ax.plot(counts, [e["mean_char_accuracy"] for e in scaling],
            "o-", color="#54a24b", lw=2, label="Annealing char accuracy (mean of 2 seeds)")
    ax.plot(counts, [e["mean_word_accuracy"] for e in scaling],
            "s-", color="#e45756", lw=2, label="Annealing word accuracy (mean)")
    ax.plot(counts, [e["mean_frequency_char_accuracy"] for e in scaling],
            "^--", color="#bab0ac", lw=1.5, label="Frequency baseline char accuracy")
    ax.set_xlabel("Cipher glyphs for 20 letters (2000-char inscription)")
    ax.set_ylabel("Held-out accuracy")
    ax.set_ylim(-0.03, 1.05)
    ax.set_title("Decipherment accuracy vs homophony (glyph count)")
    ax.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(images / "accuracy_vs_glyph_count.png")
    plt.close(fig)

    # 3. Annealing convergence (main setting, all restarts).
    fig, ax = plt.subplots(figsize=(7, 4.4))
    for i, restart in enumerate(restarts):
        ax.plot(restart.trace_iterations, restart.objective_trace,
                lw=1.4, alpha=0.85, label=f"restart {i}")
    ax.axhline(results["true_key_objective"], color="black", ls="--", lw=1.2,
               label="true key objective")
    ax.set_xlabel("Annealing proposals")
    ax.set_ylabel("Best objective so far (LM score - KL penalty)")
    ax.set_title("Simulated annealing convergence, main setting (60 glyphs, 3000 chars)")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    fig.savefig(images / "annealing_convergence.png")
    plt.close(fig)

    # 4. Confusion / recovery heatmap on held-out text (main setting).
    decoded = HomophonicCipher.decrypt(heldout_ct, best_mapping)
    matrix = confusion_matrix(decoded, heldout_text)
    row_sums = matrix.sum(axis=1, keepdims=True)
    normalised = np.divide(matrix, row_sums, out=np.zeros_like(matrix),
                           where=row_sums > 0)
    fig, ax = plt.subplots(figsize=(6.4, 5.4))
    image = ax.imshow(normalised, cmap="viridis", vmin=0, vmax=1)
    ax.set_xticks(range(len(ALPHABET)), list(ALPHABET), fontsize=8)
    ax.set_yticks(range(len(ALPHABET)), list(ALPHABET), fontsize=8)
    ax.set_xlabel("Decoded letter")
    ax.set_ylabel("True letter")
    ax.set_title("Held-out letter confusion, annealing (row-normalised)")
    ax.grid(False)
    fig.colorbar(image, ax=ax, shrink=0.85, label="fraction of true-letter tokens")
    fig.tight_layout()
    fig.savefig(images / "confusion_heatmap.png")
    plt.close(fig)


if __name__ == "__main__":
    main()
