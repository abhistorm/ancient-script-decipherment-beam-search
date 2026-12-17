# Ancient Script Decipherment with Beam Search, EM and Simulated Annealing

Can you read a script you have never seen, in a language you know, with no
key and no bilingual text? This project builds that problem synthetically
and solves it with classical decipherment machinery, implemented from
scratch in NumPy (no ML libraries).

A synthetic language (20 letters, 900-word vocabulary, grammar templates,
Zipf word frequencies) is enciphered with a **many-to-one homophonic
substitution cipher**: 60 glyphs for 20 letters, frequent letters getting
more glyphs (7 for `a`, 1 for `v`), which flattens glyph frequencies and
defeats frequency matching. The decipherer knows the language only through
an 80,004-character reference corpus used to train a character-trigram
language model. It must recover the glyph-to-letter mapping from a single
3,003-character "inscription", and is evaluated on a separate held-out
ciphertext under the same key.

> **Honest disclaimer:** everything here is synthetic and seeded. The
> language is invented and more regular than any real language, word
> dividers are preserved, the alphabet size and glyph-allocation prior are
> known, and the LM is trained on the same distribution that generated the
> inscription. The numbers below measure this controlled setting, not
> performance on a real undeciphered script. All metrics are copied exactly
> from [`results/results.json`](results/results.json), produced by actually
> running `scripts/run_experiment.py` (runtime 197.7 s).

## Headline results (main setting: 60 glyphs, 3,003-char inscription)

Held-out evaluation on 4,000 characters of unseen ciphertext, same key:

| Method | Char acc | Word acc | Glyph recovery | Token-weighted recovery | Objective |
|---|---|---|---|---|---|
| Frequency baseline | 0.1398 | 0.0015 | 0.1333 | 0.1383 | -9547.53 |
| Random baseline | 0.1232 | 0.0044 | 0.0833 | 0.1263 | -9705.98 |
| EM (soft, bigram, Sinkhorn) | 0.2492 | 0.0044 | 0.2167 | 0.2372 | -9389.02 |
| Beam search (width 40) | 0.2410 | 0.0276 | 0.1833 | 0.2300 | -7002.87 |
| Beam search + hill climbing | 1.0000 | 1.0000 | 1.0000 | 1.0000 | -5411.04 |
| Simulated annealing (6 restarts) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | -5411.04 |
| True key (reference) | — | — | — | — | -5411.04 |

Both beam+hill-climbing and annealing recover the **entire key exactly**,
reaching the true key's objective. Annealing restart char accuracies were
`[1.0, 0.3287, 1.0, 1.0, 1.0, 1.0]` — a success rate (char acc > 0.9) of
0.8333, which is why restarts and best-objective selection matter: the
failed restart is identifiable without knowing the truth because its
objective is far worse. Frequency matching (0.1398) is barely above the
random baseline, exactly as homophony intends. EM and raw beam search get
the broad structure but not the key; the greedy hill-climbing polish on top
of the beam result is what closes the gap.

Example from the main run (glyph ids, then decoded vs true plaintext):

```text
<17><26> <17><52><28><41><12><26> <32><11><17><57><39><29> <32><26> <07><11><47><09><14><45> ...
ka kanona bakotu ba cagiwe lo kegaki kito rupamul tit rikalo sisono pitiwal ma sapila ...
ka kanona bakotu ba cagiwe lo kegaki kito rupamul tit rikalo sisono pitiwal ma sapila ...
```

## The objective, and the degenerate optimum it must avoid

The search maximises

```text
objective(mapping) = trigram-LM log-probability of the decoded inscription
                     - beta * N * KL(decoded letter distribution
                                     || language letter distribution)
```

subject to at most 7 glyphs per letter (2.2x the average) and at least one
glyph per letter, with `beta = 1.0`.

The KL penalty and the cap are essential. With a many-to-one cipher, the raw
LM score has a **degenerate optimum**: collapse every glyph onto two
frequent letters so the text decodes as alternating common syllables
(`ma mamama mamama ...`). While building this project, that collapsed
mapping scored *higher* under the raw trigram LM than the true key. The
distribution-matching penalty makes collapse expensive — real text uses all
20 letters at roughly their natural rates — and the glyph cap bounds it
structurally. This is the single most important design decision in the
project.

## Scaling behaviour

Annealing (4 restarts, 15,000 proposals each), mean of 2 independent
inscription/key seeds per point; per-seed values are in `results.json`.

Inscription size at 60 glyphs — a sharp phase transition between 700 and
1,000 characters:

| Inscription chars | Char acc | Word acc | Glyph recovery | Frequency baseline char acc |
|---|---|---|---|---|
| 400 | 0.4250 | 0.0651 | 0.3584 | 0.1136 |
| 700 | 0.5461 | 0.3678 | 0.5000 | 0.1640 |
| 1000 | 0.9901 | 0.9527 | 0.9833 | 0.1726 |
| 1500 | 0.9825 | 0.9186 | 0.9750 | 0.1366 |
| 2200 | 1.0000 | 1.0000 | 1.0000 | 0.1804 |
| 3000 | 1.0000 | 1.0000 | 1.0000 | 0.1593 |

Glyph count at a fixed 2,000-char inscription — more homophony needs more
text; at 90+ glyphs the two seeds diverge (one seed still succeeds, the
other falls into a local optimum), so the mean hides bimodality that the
per-seed points in the figure show:

| Glyphs (for 20 letters) | Char acc | Word acc | Glyph recovery | Frequency baseline char acc |
|---|---|---|---|---|
| 20 (simple substitution) | 1.0000 | 1.0000 | 1.0000 | 0.6108 |
| 40 | 1.0000 | 1.0000 | 1.0000 | 0.1648 |
| 60 | 0.9928 | 0.9658 | 0.9916 | 0.1739 |
| 90 | 0.6983 | 0.4360 | 0.6556 | 0.1364 |
| 120 | 0.5629 | 0.4360 | 0.5250 | 0.1265 |

The LM itself has held-out perplexity 6.0536 over the 21-symbol alphabet
(20 letters + space); the analytic expected char accuracy of a
frequency-drawn random mapping is 0.0764.

## Figures

![Accuracy vs inscription size](docs/images/accuracy_vs_corpus_size.png)

![Accuracy vs glyph count](docs/images/accuracy_vs_glyph_count.png)

![Annealing convergence](docs/images/annealing_convergence.png)

![Held-out confusion heatmap](docs/images/confusion_heatmap.png)

The confusion heatmap is a clean diagonal because the main-setting key was
recovered exactly; the scaling figures are where the errors live.

## Method

1. **Synthetic language** (`src/language.py`) — CV-syllable phonotactics with
   skewed onset/vowel/coda weights, 900 words in 5 classes
   (function/noun/verb/adjective/adverb), Zipf frequencies within class,
   sentences from 10 grammar templates.
2. **Homophonic cipher** (`src/cipher.py`) — glyph allocation proportional
   to `letter_probability ** 0.7` (at least 1 per letter, largest-remainder
   rounding); each letter's homophones are chosen with unequal gamma-drawn
   weights, so some glyphs are rare even for common letters.
3. **Character-trigram LM** (`src/lm.py`) — interpolated
   trigram/bigram/unigram/uniform model over letters + space, trained on a
   reference corpus; the full log-probability table is materialised flat.
4. **Search** (`src/search.py`) —
   - *Frequency matching*: glyph frequency ranks matched to expected
     per-glyph frequency ranks (baseline + initialisation).
   - *EM*: deterministic-annealing EM over soft glyph-to-letter posteriors
     with bigram context, Sinkhorn-normalised so each letter receives its
     expected share of glyphs; hardened by argmax.
   - *Beam search*: glyphs assigned most-frequent-first, keeping the 40
     best partial mappings under count-weighted bigram+trigram score of
     fully assigned n-grams, respecting the glyph cap.
   - *Simulated annealing*: reassign (70%) and swap (30%) moves, glyphs
     proposed proportionally to sqrt(count), geometric temperature schedule
     18.0 to 0.25, multiple restarts seeded from frequency/EM/beam/
     perturbed/random mappings, each polished by greedy hill climbing
     (best reassignment per glyph + improving swaps).
   - Scoring is delta-based: the objective depends on the ciphertext only
     through its distinct-trigram counts, so changing one glyph's letter
     re-scores only the trigrams that glyph participates in; the KL term
     delta is O(1). Delta scoring is unit-tested against full rescoring.
5. **Evaluation** (`src/evaluate.py`) — mapping learned on one inscription,
   evaluated on held-out ciphertext: char accuracy, word accuracy, glyph
   recovery, token-weighted recovery, confusion matrix.

## How to run

```bash
pip install -r requirements.txt   # numpy, matplotlib only
python3 scripts/run_experiment.py  # ~3.5 min; writes results/results.json + docs/images/
python3 -m unittest discover -s tests -v
```

## Project layout

```text
src/language.py     synthetic language: vocabulary, grammar, corpus sampler
src/cipher.py       homophonic cipher, glyph allocation, capacity cap
src/lm.py           interpolated character-trigram language model
src/search.py       objective + delta scoring, frequency/EM/beam/annealing/hill-climb
src/baselines.py    frequency and random baselines
src/evaluate.py     char/word accuracy, key recovery, confusion matrix
scripts/run_experiment.py  full experiment, results.json, figures
tests/              unittest suite (language, cipher, LM, search, evaluation)
results/results.json       every number quoted above
docs/images/        figures from the actual run
```

## Limitations

- **Synthetic, regular language.** CV phonotactics and a 900-word vocabulary
  make letter statistics far more informative than in a real language; the
  exact-recovery results would not transfer directly to a real script.
- **Word dividers are known.** Removing spaces (scriptio continua) is a much
  harder problem and is not attempted here.
- **Known alphabet and allocation prior.** The decipherer knows there are 20
  letters, roughly how glyphs are allocated, and caps glyphs per letter at
  2.2x the average. A real decipherment must infer all of that.
- **LM matches the inscription's distribution.** No dialect shift, genre
  shift, spelling variation, damage, or transcription noise.
- **Homophone choice is i.i.d.** Real scribes have positional and
  contextual glyph preferences.
- **Small seed counts.** The main setting is one seed; scaling points average
  2 seeds, and near the phase transition outcomes are bimodal (see the 700-
  char and 90/120-glyph per-seed values in `results.json`), so means there
  should be read as "sometimes solved, sometimes not", not as typical
  partial accuracy.
- **EM is weak here** (0.2492 char acc): bigram context plus soft
  assignments do not pin down 60 glyphs; it is included as a comparison and
  an annealing seed, not as a competitive method at this glyph count.

## License

MIT — see [LICENSE](LICENSE).
