"""Decipherment search: find the symbol->letter mapping that maximises

    objective(mapping) = trigram-LM log-probability of the decoded text
                         - beta * N * KL(decoded letter distribution
                                         || language letter distribution)

subject to a cap on how many glyphs may map to any one letter and at least
one glyph per letter.

The KL term and the cap are essential, not decorative.  With a many-to-one
homophonic cipher the raw LM score has a degenerate optimum: collapse every
glyph onto two frequent letters (e.g. decode everything as alternating
``ma ma mama``) and the "text" is made of common syllables, scoring higher
than the true decipherment.  The distribution-matching penalty makes that
collapse expensive, and the glyph cap bounds it structurally.  (This failure
was observed directly while building this project; see the README.)

Four strategies optimise (approximations of) this objective:

1. ``frequency_mapping``   - match glyph frequency ranks to expected
   per-glyph letter frequency ranks (baseline and initialisation).
2. ``em_mapping``          - deterministic-annealing EM over soft
   symbol->letter posteriors with bigram context, Sinkhorn-normalised so
   each letter receives its expected share of glyphs.
3. ``beam_search_mapping`` - assign glyphs most-frequent-first, keeping the
   best partial mappings under bigram+trigram score, respecting the cap.
4. ``anneal`` / ``anneal_with_restarts`` - simulated annealing over hard
   mappings (reassign + swap moves) with restarts, polished by greedy hill
   climbing.  This is the main method; EM/beam/frequency mappings seed it.

Efficiency: the LM term depends on the ciphertext only through its
distinct-trigram counts.  ``TrigramScorer`` precomputes those plus, for each
glyph, the distinct trigrams it participates in, so changing one glyph's
letter is delta-scored by touching only the affected trigrams.  The KL term
delta is O(1) (only two letters' counts change).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .cipher import SPACE_TOKEN, capacity_cap, estimate_allocation
from .language import ALPHABET, SPACE_INDEX
from .lm import VOCAB_SIZE, CharNGramLM

N_LETTERS = len(ALPHABET)
DEFAULT_BETA = 1.0


# ---------------------------------------------------------------------- #
# Distinct-trigram scorer
# ---------------------------------------------------------------------- #
class TrigramScorer:
    """LM score of mappings against a ciphertext, via distinct trigrams.

    Glyphs are extended with a space pseudo-glyph at index ``n_symbols``
    whose letter is fixed to ``SPACE_INDEX``.
    """

    def __init__(self, ciphertext: np.ndarray, n_symbols: int, lm: CharNGramLM):
        self.n_symbols = n_symbols
        self.lm = lm
        ext = np.where(ciphertext == SPACE_TOKEN, n_symbols, ciphertext)
        self.extended = ext
        base = n_symbols + 1
        keys = (ext[:-2] * base + ext[1:-1]) * base + ext[2:]
        uniq, counts = np.unique(keys, return_counts=True)
        self.tri_a = (uniq // (base * base)).astype(np.int64)
        self.tri_b = ((uniq // base) % base).astype(np.int64)
        self.tri_c = (uniq % base).astype(np.int64)
        self.tri_counts = counts.astype(float)
        bkeys = ext[:-1] * base + ext[1:]
        buniq, bcounts = np.unique(bkeys, return_counts=True)
        self.bi_a = (buniq // base).astype(np.int64)
        self.bi_b = (buniq % base).astype(np.int64)
        self.bi_counts = bcounts.astype(float)
        self.bigram_matrix = np.zeros((base, base))
        self.bigram_matrix[self.bi_a, self.bi_b] = self.bi_counts
        tokens = ciphertext[ciphertext != SPACE_TOKEN]
        self.symbol_counts = np.bincount(tokens, minlength=n_symbols).astype(float)
        self.n_tokens = float(self.symbol_counts.sum())
        self._affected = [
            np.flatnonzero((self.tri_a == s) | (self.tri_b == s) | (self.tri_c == s))
            for s in range(n_symbols)
        ]
        self._affected_bi = [
            np.flatnonzero((self.bi_a == s) | (self.bi_b == s))
            for s in range(n_symbols)
        ]

    def _full_mapping(self, mapping: np.ndarray) -> np.ndarray:
        full = np.empty(self.n_symbols + 1, dtype=np.int64)
        full[: self.n_symbols] = mapping
        full[self.n_symbols] = SPACE_INDEX
        return full

    def contributions(self, mapping: np.ndarray) -> np.ndarray:
        full = self._full_mapping(mapping)
        flat = (full[self.tri_a] * VOCAB_SIZE + full[self.tri_b]) * VOCAB_SIZE + full[self.tri_c]
        return self.tri_counts * self.lm.log_trigram[flat]

    def score(self, mapping: np.ndarray) -> float:
        """Pure trigram-LM log-probability (no KL penalty)."""
        return float(self.contributions(mapping).sum())


# ---------------------------------------------------------------------- #
# Objective state with delta evaluation
# ---------------------------------------------------------------------- #
class ObjectiveState:
    """A mapping with cached contributions; delta-scores single-glyph moves."""

    def __init__(self, scorer: TrigramScorer, mapping: np.ndarray,
                 beta: float = DEFAULT_BETA):
        self.scorer = scorer
        self.beta = beta
        self.letter_probs = scorer.lm.letter_probs
        self.mapping = mapping.astype(np.int64).copy()
        self.contrib = scorer.contributions(self.mapping)
        self.lm_total = float(self.contrib.sum())
        self.letter_token_counts = np.zeros(N_LETTERS)
        for symbol in range(scorer.n_symbols):
            self.letter_token_counts[self.mapping[symbol]] += scorer.symbol_counts[symbol]
        self.glyphs_per_letter = np.bincount(self.mapping, minlength=N_LETTERS)
        self.total = self.lm_total + self._kl_term(self.letter_token_counts)

    # KL penalty: -beta * sum_a c_a * log(c_a / (N p_a))
    def _kl_term(self, counts: np.ndarray) -> float:
        n = counts.sum()
        nonzero = counts > 0
        return float(-self.beta * np.sum(
            counts[nonzero] * np.log(counts[nonzero] / (n * self.letter_probs[nonzero]))
        ))

    def _kl_delta(self, changes: list[tuple[int, float]]) -> float:
        """KL-term change from (letter, token-count delta) pairs, O(len)."""
        n = self.scorer.n_tokens
        delta = 0.0
        merged: dict[int, float] = {}
        for letter, dc in changes:
            merged[letter] = merged.get(letter, 0.0) + dc
        for letter, dc in merged.items():
            if dc == 0:
                continue
            before = self.letter_token_counts[letter]
            after = before + dc
            p = self.letter_probs[letter]
            term_before = before * math.log(before / (n * p)) if before > 0 else 0.0
            term_after = after * math.log(after / (n * p)) if after > 0 else 0.0
            delta -= self.beta * (term_after - term_before)
        return delta

    def objective_of(self, mapping: np.ndarray) -> float:
        return ObjectiveState(self.scorer, mapping, self.beta).total

    # -- single-glyph reassignment ------------------------------------ #
    def delta_reassign(self, symbol: int, new_letter: int):
        scorer = self.scorer
        idx = scorer._affected[symbol]
        old_letter = int(self.mapping[symbol])
        if len(idx):
            full = scorer._full_mapping(self.mapping)
            a = np.where(scorer.tri_a[idx] == symbol, new_letter, full[scorer.tri_a[idx]])
            b = np.where(scorer.tri_b[idx] == symbol, new_letter, full[scorer.tri_b[idx]])
            c = np.where(scorer.tri_c[idx] == symbol, new_letter, full[scorer.tri_c[idx]])
            flat = (a * VOCAB_SIZE + b) * VOCAB_SIZE + c
            new_contrib = scorer.tri_counts[idx] * scorer.lm.log_trigram[flat]
            lm_delta = float(new_contrib.sum() - self.contrib[idx].sum())
        else:
            new_contrib = np.empty(0)
            lm_delta = 0.0
        count = scorer.symbol_counts[symbol]
        kl_delta = self._kl_delta([(old_letter, -count), (new_letter, count)])
        return lm_delta + kl_delta, lm_delta, idx, new_contrib

    def apply_reassign(self, symbol: int, new_letter: int, pack) -> None:
        delta, lm_delta, idx, new_contrib = pack
        old_letter = int(self.mapping[symbol])
        count = self.scorer.symbol_counts[symbol]
        self.mapping[symbol] = new_letter
        if len(idx):
            self.contrib[idx] = new_contrib
        self.lm_total += lm_delta
        self.total += delta
        self.letter_token_counts[old_letter] -= count
        self.letter_token_counts[new_letter] += count
        self.glyphs_per_letter[old_letter] -= 1
        self.glyphs_per_letter[new_letter] += 1

    def propose_reassign(self, symbol: int, new_letter: int) -> float:
        pack = self.delta_reassign(symbol, new_letter)
        self.apply_reassign(symbol, new_letter, pack)
        return pack[0]

    # -- swap two glyphs' letters ------------------------------------- #
    def try_swap(self, s1: int, s2: int) -> float:
        """Apply a swap and return its objective delta (caller may revert)."""
        l1, l2 = int(self.mapping[s1]), int(self.mapping[s2])
        d1 = self.propose_reassign(s1, l2)
        d2 = self.propose_reassign(s2, l1)
        return d1 + d2

    def revert_swap(self, s1: int, s2: int) -> None:
        l1, l2 = int(self.mapping[s1]), int(self.mapping[s2])
        self.propose_reassign(s1, l2)
        self.propose_reassign(s2, l1)


def objective_value(scorer: TrigramScorer, mapping: np.ndarray,
                    beta: float = DEFAULT_BETA) -> float:
    return ObjectiveState(scorer, mapping, beta).total


# ---------------------------------------------------------------------- #
# 1. Frequency matching (baseline + initialisation)
# ---------------------------------------------------------------------- #
def frequency_mapping(scorer: TrigramScorer, letter_probs: np.ndarray) -> np.ndarray:
    """Match glyph-frequency ranks to expected per-glyph frequency ranks.

    Each letter contributes ``estimate_allocation`` slots whose expected
    glyph frequency is ``p_letter / slots``; glyphs sorted by observed
    frequency are assigned to slots sorted by expected frequency.  Homophony
    flattens glyph frequencies, so this is easily fooled -- the baseline the
    LM-guided search must beat.
    """
    allocation = estimate_allocation(scorer.n_symbols, letter_probs)
    slots: list[tuple[float, int]] = []
    for letter in range(N_LETTERS):
        expected = letter_probs[letter] / allocation[letter]
        slots.extend([(expected, letter)] * int(allocation[letter]))
    slots.sort(key=lambda item: -item[0])
    symbol_order = np.argsort(-scorer.symbol_counts)
    mapping = np.zeros(scorer.n_symbols, dtype=np.int64)
    for rank, symbol in enumerate(symbol_order):
        mapping[symbol] = slots[rank][1]
    return mapping


def random_mapping(scorer: TrigramScorer, letter_probs: np.ndarray,
                   rng: np.random.Generator) -> np.ndarray:
    """Random mapping respecting the glyph cap and >=1 glyph per letter."""
    cap = capacity_cap(scorer.n_symbols)
    mapping = np.zeros(scorer.n_symbols, dtype=np.int64)
    counts = np.zeros(N_LETTERS, dtype=int)
    order = rng.permutation(scorer.n_symbols)
    # Guarantee every letter appears at least once.
    for letter, symbol in enumerate(order[:N_LETTERS]):
        mapping[symbol] = letter
        counts[letter] += 1
    for symbol in order[N_LETTERS:]:
        choices = np.flatnonzero(counts < cap)
        probs = letter_probs[choices]
        letter = int(rng.choice(choices, p=probs / probs.sum()))
        mapping[symbol] = letter
        counts[letter] += 1
    return mapping


# ---------------------------------------------------------------------- #
# 2. Deterministic-annealing EM with Sinkhorn normalisation
# ---------------------------------------------------------------------- #
def em_mapping(scorer: TrigramScorer, lm: CharNGramLM, seed: int = 0,
               iterations: int = 80) -> tuple[np.ndarray, list[float]]:
    """Soft EM over q(glyph -> letter) using bigram context.

    E-step: expected decoded bigram counts Q^T C Q from the cipher bigram
    matrix C.  M-step: each glyph's posterior from its left/right context
    log-probabilities, exponentiated at an annealed temperature, then
    Sinkhorn-normalised so rows sum to 1 and columns sum to each letter's
    expected glyph allocation -- the soft version of the capacity cap.
    Returns the argmax mapping and the expected bigram log-likelihood trace.
    """
    rng = np.random.default_rng(seed)
    n = scorer.n_symbols
    base = n + 1
    counts = scorer.bigram_matrix
    symbol_totals = np.maximum(scorer.symbol_counts, 1.0)
    column_targets = estimate_allocation(n, lm.letter_probs).astype(float)

    q = np.zeros((base, VOCAB_SIZE))
    noise = rng.normal(0.0, 0.35, size=(n, N_LETTERS))
    log_init = np.log(lm.letter_probs)[None, :] + noise
    log_init -= log_init.max(axis=1, keepdims=True)
    q[:n, :N_LETTERS] = np.exp(log_init)
    q[:n] /= q[:n].sum(axis=1, keepdims=True)
    q[n, SPACE_INDEX] = 1.0

    log_cond = lm.log_bigram_cond
    trace: list[float] = []
    for step in range(iterations):
        frac = step / max(iterations - 1, 1)
        temperature = 2.0 * (0.25 / 2.0) ** frac
        right = counts @ (q @ log_cond.T)   # sum_t C[s,t] sum_b q[t,b] logP(b|a)
        left = counts.T @ (q @ log_cond)    # sum_t C[t,s] sum_b q[t,b] logP(a|b)
        log_q = (right[:n, :N_LETTERS] + left[:n, :N_LETTERS]) / (
            symbol_totals[:, None] * temperature
        )
        log_q += 0.5 * np.log(lm.letter_probs)[None, :]
        log_q -= log_q.max(axis=1, keepdims=True)
        new_q = np.exp(log_q)
        # Sinkhorn: rows -> 1, columns -> expected allocation.
        for _ in range(30):
            new_q *= (column_targets / np.maximum(new_q.sum(axis=0), 1e-12))[None, :]
            new_q /= np.maximum(new_q.sum(axis=1, keepdims=True), 1e-12)
        q[:n, :N_LETTERS] = 0.5 * q[:n, :N_LETTERS] + 0.5 * new_q
        q[:n] /= q[:n].sum(axis=1, keepdims=True)
        expected = q.T @ counts @ q
        trace.append(float((expected * log_cond).sum() / max(counts.sum(), 1.0)))

    mapping = np.argmax(q[:n, :N_LETTERS], axis=1).astype(np.int64)
    return mapping, trace


# ---------------------------------------------------------------------- #
# 3. Beam search over glyph assignments
# ---------------------------------------------------------------------- #
@dataclass
class _BeamState:
    mapping: np.ndarray  # -1 = unassigned
    score: float


def beam_search_mapping(scorer: TrigramScorer, lm: CharNGramLM,
                        beam_width: int = 40) -> tuple[np.ndarray, float]:
    """Assign glyphs most-frequent-first, keeping the best partial mappings.

    Partial score: every distinct bigram/trigram whose glyphs are all
    assigned (space counts as assigned), count-weighted, plus a unigram
    prior term.  The glyph cap is enforced, and letters still unused when
    few glyphs remain are forced in so every letter gets >= 1 glyph.
    """
    n = scorer.n_symbols
    cap = capacity_cap(n)
    order = [int(s) for s in np.argsort(-scorer.symbol_counts)]
    log_letter = np.log(lm.letter_probs)
    beam = [_BeamState(np.full(n, -1, dtype=np.int64), 0.0)]

    for depth, symbol in enumerate(order):
        tri_idx = scorer._affected[symbol]
        bi_idx = scorer._affected_bi[symbol]
        remaining_after = n - depth - 1
        candidates: list[_BeamState] = []
        for state in beam:
            used = np.bincount(state.mapping[state.mapping >= 0],
                                minlength=N_LETTERS)
            unused = np.flatnonzero(used == 0)
            full = np.empty(n + 1, dtype=np.int64)
            full[:n] = state.mapping
            full[n] = SPACE_INDEX
            for letter in range(N_LETTERS):
                if used[letter] >= cap:
                    continue
                if len(unused) > remaining_after and letter not in unused:
                    continue  # must reserve glyphs for unused letters
                full[symbol] = letter
                gain = scorer.symbol_counts[symbol] * log_letter[letter]
                a, b, c = scorer.tri_a[tri_idx], scorer.tri_b[tri_idx], scorer.tri_c[tri_idx]
                la, lb, lc = full[a], full[b], full[c]
                done = (la >= 0) & (lb >= 0) & (lc >= 0)
                if done.any():
                    flat = (la[done] * VOCAB_SIZE + lb[done]) * VOCAB_SIZE + lc[done]
                    gain += float((scorer.tri_counts[tri_idx][done]
                                   * lm.log_trigram[flat]).sum())
                ba, bb = scorer.bi_a[bi_idx], scorer.bi_b[bi_idx]
                lba, lbb = full[ba], full[bb]
                bdone = (lba >= 0) & (lbb >= 0)
                if bdone.any():
                    gain += float((scorer.bi_counts[bi_idx][bdone]
                                   * lm.log_bigram_cond[lba[bdone], lbb[bdone]]).sum())
                new_mapping = state.mapping.copy()
                new_mapping[symbol] = letter
                candidates.append(_BeamState(new_mapping, state.score + float(gain)))
        candidates.sort(key=lambda s: -s.score)
        beam = candidates[:beam_width]

    best = beam[0]
    return best.mapping.astype(np.int64), objective_value(scorer, best.mapping)


# ---------------------------------------------------------------------- #
# 4. Hill climbing + simulated annealing (main method)
# ---------------------------------------------------------------------- #
def hill_climb(state: ObjectiveState, max_passes: int = 25) -> ObjectiveState:
    """Greedy improvement: best reassignment per glyph, then improving swaps."""
    scorer = state.scorer
    cap = capacity_cap(scorer.n_symbols)
    active = [int(s) for s in np.flatnonzero(scorer.symbol_counts > 0)]
    for _ in range(max_passes):
        improved = False
        for symbol in active:
            current = int(state.mapping[symbol])
            if state.glyphs_per_letter[current] <= 1:
                continue
            best_letter, best_pack = current, None
            for letter in range(N_LETTERS):
                if letter == current or state.glyphs_per_letter[letter] >= cap:
                    continue
                pack = state.delta_reassign(symbol, letter)
                if pack[0] > 1e-9 and (best_pack is None or pack[0] > best_pack[0]):
                    best_letter, best_pack = letter, pack
            if best_pack is not None:
                state.apply_reassign(symbol, best_letter, best_pack)
                improved = True
        # Swap pass (first-improvement).
        for i, s1 in enumerate(active):
            for s2 in active[i + 1:]:
                if state.mapping[s1] == state.mapping[s2]:
                    continue
                delta = state.try_swap(s1, s2)
                if delta > 1e-9:
                    improved = True
                else:
                    state.revert_swap(s1, s2)
        if not improved:
            break
    return state


@dataclass
class AnnealResult:
    mapping: np.ndarray
    objective: float
    lm_score: float
    objective_trace: list[float] = field(default_factory=list)
    trace_iterations: list[int] = field(default_factory=list)
    accepted: int = 0
    proposals: int = 0


def anneal(scorer: TrigramScorer, lm: CharNGramLM, init: np.ndarray,
           seed: int = 0, iterations: int = 25000,
           t_start: float = 18.0, t_end: float = 0.25,
           beta: float = DEFAULT_BETA, trace_every: int = 500) -> AnnealResult:
    """One simulated-annealing run from ``init``, then hill climbing.

    Moves: 70% reassign one glyph to a new letter (respecting the cap and
    >=1 glyph per letter), 30% swap two glyphs' letters.  Glyphs are
    proposed with probability proportional to sqrt(count).  Proposal streams
    are pre-sampled vectorially for speed.
    """
    rng = np.random.default_rng(seed)
    cap = capacity_cap(scorer.n_symbols)
    state = ObjectiveState(scorer, init, beta)
    active = np.flatnonzero(scorer.symbol_counts > 0)
    weights = np.sqrt(scorer.symbol_counts[active])
    weights = weights / weights.sum()

    prop_symbol = rng.choice(active, size=iterations, p=weights)
    prop_partner = rng.choice(active, size=iterations, p=weights)
    prop_letter = rng.choice(N_LETTERS, size=iterations, p=lm.letter_probs)
    prop_uniform = rng.random(iterations)
    prop_is_swap = rng.random(iterations) < 0.30

    best_mapping = state.mapping.copy()
    best_objective = state.total
    result = AnnealResult(mapping=best_mapping, objective=best_objective, lm_score=0.0)

    for step in range(iterations):
        temperature = t_start * (t_end / t_start) ** (step / max(iterations - 1, 1))
        result.proposals += 1
        if prop_is_swap[step]:
            s1, s2 = int(prop_symbol[step]), int(prop_partner[step])
            if s1 != s2 and state.mapping[s1] != state.mapping[s2]:
                delta = state.try_swap(s1, s2)
                if delta < 0 and prop_uniform[step] >= math.exp(delta / temperature):
                    state.revert_swap(s1, s2)
                else:
                    result.accepted += 1
        else:
            symbol = int(prop_symbol[step])
            new_letter = int(prop_letter[step])
            old_letter = int(state.mapping[symbol])
            if (new_letter != old_letter
                    and state.glyphs_per_letter[new_letter] < cap
                    and state.glyphs_per_letter[old_letter] > 1):
                pack = state.delta_reassign(symbol, new_letter)
                if pack[0] >= 0 or prop_uniform[step] < math.exp(pack[0] / temperature):
                    state.apply_reassign(symbol, new_letter, pack)
                    result.accepted += 1
        if state.total > best_objective:
            best_objective = state.total
            best_mapping = state.mapping.copy()
        if step % trace_every == 0 or step == iterations - 1:
            result.objective_trace.append(float(best_objective))
            result.trace_iterations.append(step)

    polished = hill_climb(ObjectiveState(scorer, best_mapping, beta))
    result.mapping = polished.mapping
    result.objective = polished.total
    result.lm_score = polished.lm_total
    return result


def anneal_with_restarts(scorer: TrigramScorer, lm: CharNGramLM,
                         seed: int = 0, restarts: int = 6,
                         iterations: int = 25000,
                         extra_inits: list[np.ndarray] | None = None,
                         ) -> tuple[AnnealResult, list[AnnealResult]]:
    """Anneal from frequency, given, perturbed-frequency and random inits."""
    rng = np.random.default_rng(seed)
    freq = frequency_mapping(scorer, lm.letter_probs)
    inits: list[np.ndarray] = [freq]
    if extra_inits:
        inits.extend(extra_inits)
    while len(inits) < restarts:
        if len(inits) % 2 == 1:
            perturbed = freq.copy()
            for _ in range(max(5, scorer.n_symbols // 3)):
                s1, s2 = rng.choice(scorer.n_symbols, size=2, replace=False)
                perturbed[s1], perturbed[s2] = perturbed[s2], perturbed[s1]
            inits.append(perturbed)
        else:
            inits.append(random_mapping(scorer, lm.letter_probs, rng))

    results = [
        anneal(scorer, lm, init, seed=int(rng.integers(1 << 30)),
               iterations=iterations)
        for init in inits[:restarts]
    ]
    best = max(results, key=lambda r: r.objective)
    return best, results
