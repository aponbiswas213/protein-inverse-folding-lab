"""Phase 5 design engine: iterative masked-refinement sequence sampling.

WHAT THIS IS
------------
A heuristic sampler that starts from an existing per-residue probability
matrix ``probs`` (L x 20, columns in ``AA`` order -- e.g. the precomputed
ProteinMPNN unconditional probs in the library, or the own-GNN probs for
live/uploaded structures) and iteratively *remasks* a subset of positions
(low-confidence and/or random) and resamples them one at a time, conditioned
on (a) the original per-residue probs, (b) a neighbour-compatibility term
from the CA neighbour graph, (c) diversity / wild-type-identity penalties,
and (d) hard constraints (fixed positions, omitted amino acids, a mutation
cap).  This is Gibbs-style refinement of an independent-position sample.

WHAT THIS IS NOT
----------------
It is NOT autoregressive ProteinMPNN sampling: the underlying model is never
re-run, so positions do not condition on each other through the network.
The neighbour term is a hand-built chemistry heuristic (hydrophobicity,
charge, polarity, size, aromaticity, Cys-Cys) plus an expected-compatibility
term derived from the neighbours' own probability rows.  It is labelled a
heuristic everywhere it surfaces.  Scores here (mean logp under the original
probs, neighbour compatibility, the self-consistency proxy) are NOT folding
validation: no structure is predicted for a design, and nothing here shows
a candidate folds, is stable, or functions.  See DESIGN_VALIDATION_NOTES.md
for why no free no-key folding API is wired in, and what to use instead.

Only dependency: numpy (already in requirements.txt).
"""
from __future__ import annotations

import math
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np

AA = "ACDEFGHIKLMNPQRSTVWY"
AA_INDEX = {a: i for i, a in enumerate(AA)}

METHOD_LABEL = "masked_refinement_heuristic"
UNVALIDATED_WARNING = (
    "UNVALIDATED candidate: heuristic masked-refinement sample, not "
    "autoregressive ProteinMPNN sampling; no folding/structure validation "
    "has been performed."
)
PROXY_LABEL = "self_consistency_proxy (NOT structure/folding validation)"

# ---------------------------------------------------------------------------
# Amino-acid chemistry table (standard textbook values, AA order above).
# Kyte-Doolittle hydropathy; net charge at ~pH 7 (His +0.1); side-chain
# volume (A^3, Zamyatnin); polar flag; aromatic flag.
# ---------------------------------------------------------------------------
_HYDRO = np.array([1.8, 2.5, -3.5, -3.5, 2.8, -0.4, -3.2, 4.5, -3.9, 3.8,
                   1.9, -3.5, -1.6, -3.5, -4.5, -0.8, -0.7, 4.2, -0.9, -1.3])
_CHARGE = np.array([0, 0, -1, -1, 0, 0, 0.1, 0, 1, 0,
                    0, 0, 0, 0, 1, 0, 0, 0, 0, 0], dtype=float)
_VOLUME = np.array([88.6, 108.5, 111.1, 138.4, 189.9, 60.1, 153.2, 166.7,
                    168.6, 166.7, 162.9, 114.1, 112.7, 143.8, 173.4, 89.0,
                    116.1, 140.0, 227.8, 193.6])
_POLAR = np.array([0, 1, 1, 1, 0, 0, 1, 0, 1, 0,
                   0, 1, 0, 1, 1, 1, 1, 0, 0, 1], dtype=float)
_AROMATIC = np.array([0, 0, 0, 0, 1, 0, 1, 0, 0, 0,
                      0, 0, 0, 0, 0, 0, 0, 0, 1, 1], dtype=float)
_CYS = AA_INDEX["C"]


def pairwise_potential() -> np.ndarray:
    """20x20 symmetric heuristic pair-compatibility matrix (logit units).

    Positive = chemically compatible neighbours, negative = clash.  Terms:
    hydrophobic-hydrophobic attraction (and hydrophobic-polar mismatch),
    opposite-charge attraction / same-charge repulsion, polar-polar
    H-bonding, aromatic stacking, a small Cys-Cys (possible disulfide)
    bonus, and a mild large-large steric penalty with large-small
    complementarity.  Mean-centred so ~0 is neutral.  This is a hand-built
    statistical-potential-style heuristic, NOT a fitted energy function and
    NOT derived from ProteinMPNN.
    """
    h = _HYDRO / 4.5                      # ~[-1, 1]
    v = (_VOLUME - _VOLUME.mean()) / _VOLUME.std()
    pot = (
        0.55 * np.outer(h, h)                                   # hydrophobic core packing / polar mismatch
        - 0.85 * np.outer(_CHARGE, _CHARGE)                     # salt bridge +, same charge -
        + 0.18 * np.outer(_POLAR, _POLAR)                       # polar-polar H-bonds
        - 0.22 * (np.outer(np.clip(h, 0, None), _POLAR)
                  + np.outer(_POLAR, np.clip(h, 0, None)))     # buried-polar / exposed-hydrophobic mismatch
        + 0.20 * np.outer(_AROMATIC, _AROMATIC)                 # aromatic stacking
        - 0.10 * np.outer(np.clip(v, 0, None), np.clip(v, 0, None))   # large-large steric
        + 0.06 * (np.outer(np.clip(v, 0, None), np.clip(-v, 0, None))
                  + np.outer(np.clip(-v, 0, None), np.clip(v, 0, None)))
    )
    pot[_CYS, _CYS] += 0.45                # possible disulfide (distance unknown: keep small)
    pot = 0.5 * (pot + pot.T)
    pot -= pot.mean()
    return pot


_PAIR = pairwise_potential()


# ---------------------------------------------------------------------------
# Neighbour graph
# ---------------------------------------------------------------------------
def neighbour_graph(ca=None, neighbours=None, length: Optional[int] = None,
                    cutoff: float = 10.0, max_neighbours: int = 12,
                    min_seq_sep: int = 2) -> List[List[int]]:
    """Build a per-residue neighbour list.

    Priority: explicit ``neighbours`` (list of lists, or an LxK array with
    -1 padding) > CA coordinates (``ca``, Lx3; neighbours within ``cutoff``
    Angstrom, sequence separation >= ``min_seq_sep``, nearest
    ``max_neighbours`` kept) > sequence-adjacency fallback (i-1, i+1),
    which is weak and only used when no structure is available.
    A 1-D ``neighbours`` array is treated as neighbour *counts* (burial),
    as stored in the library assets, and ignored here -- pass ``ca``.
    """
    if neighbours is not None:
        arr = np.asarray(neighbours, dtype=object) \
            if isinstance(neighbours, (list, tuple)) else np.asarray(neighbours)
        if arr.ndim == 2 or (arr.ndim == 1 and arr.dtype == object):
            graph = []
            for i, row in enumerate(arr):
                graph.append(sorted({int(j) for j in np.ravel(row)
                                     if j is not None and int(j) >= 0 and int(j) != i}))
            return graph
        # 1-D counts: fall through to ca / fallback.
        if length is None:
            length = len(arr)
    if ca is not None:
        coords = np.asarray(ca, dtype=float)
        if coords.ndim != 2 or coords.shape[1] != 3:
            raise ValueError("ca must be an Lx3 array of CA coordinates")
        L = len(coords)
        d = np.sqrt(((coords[:, None, :] - coords[None, :, :]) ** 2).sum(-1))
        idx = np.arange(L)
        d[np.abs(idx[:, None] - idx[None, :]) < min_seq_sep] = np.inf
        graph = []
        for i in range(L):
            cand = np.where(d[i] <= cutoff)[0]
            cand = cand[np.argsort(d[i][cand])][:max_neighbours]
            graph.append(sorted(int(j) for j in cand))
        return graph
    if length is None:
        raise ValueError("neighbour_graph needs ca, neighbours, or length")
    return [[j for j in (i - 1, i + 1) if 0 <= j < length]
            for i in range(length)]


def _validate_probs(probs, wt: str) -> np.ndarray:
    p = np.asarray(probs, dtype=float)
    if p.ndim != 2 or p.shape[1] != 20:
        raise ValueError(f"probs must be Lx20, got shape {p.shape}")
    if p.shape[0] != len(wt):
        raise ValueError(f"probs has {p.shape[0]} rows but wt length is {len(wt)}")
    if not np.all(np.isfinite(p)) or (p < 0).any():
        raise ValueError("probs must be finite and non-negative")
    p = np.clip(p, 1e-12, None)
    return p / p.sum(axis=1, keepdims=True)


def _allowed_mask(L: int, omit_global: str = "",
                  omit_per_position=None) -> np.ndarray:
    """Lx20 bool mask of allowed amino acids under omit constraints."""
    allowed = np.ones((L, 20), dtype=bool)
    for a in str(omit_global or "").upper():
        if a in AA_INDEX:
            allowed[:, AA_INDEX[a]] = False
    if omit_per_position:
        items = omit_per_position.items() if isinstance(omit_per_position, Mapping) \
            else enumerate(omit_per_position)
        for i, omitted in items:
            if omitted is None:
                continue
            i = int(i)
            if not (0 <= i < L):
                raise ValueError(f"omit_per_position index {i} out of range 0..{L-1}")
            for a in str(omitted).upper():
                if a in AA_INDEX:
                    allowed[i, AA_INDEX[a]] = False
    if not allowed.any(axis=1).all():
        bad = int(np.where(~allowed.any(axis=1))[0][0])
        raise ValueError(f"omit constraints leave no amino acid allowed at position {bad}")
    return allowed


def _expected_compatibility(p: np.ndarray, graph: List[List[int]]) -> np.ndarray:
    """Lx20: expected pair compatibility of each candidate AA with the
    neighbours' probability distributions (probs-derived context term)."""
    # context[i] = mean neighbour prob row; compat[i, a] = sum_b ctx[b]*PAIR[a, b]
    ctx = np.zeros_like(p)
    for i, nbrs in enumerate(graph):
        ctx[i] = p[nbrs].mean(axis=0) if nbrs else p[i]
    return ctx @ _PAIR.T


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------
def neighbour_compatibility(seq: str, graph: List[List[int]]) -> float:
    """Mean pairwise-potential value over neighbour edges (heuristic).
    0.0 when there are no edges / no standard residues on an edge."""
    vals = []
    for i, nbrs in enumerate(graph):
        if seq[i] not in AA_INDEX:
            continue
        for j in nbrs:
            if j > i and seq[j] in AA_INDEX:
                vals.append(_PAIR[AA_INDEX[seq[i]], AA_INDEX[seq[j]]])
    return float(np.mean(vals)) if vals else 0.0


def _burial_norm(graph, burial, L) -> np.ndarray:
    if burial is not None:
        b = np.asarray(burial, dtype=float).ravel()
        if len(b) != L:
            raise ValueError("burial must have one value per residue")
    else:
        b = np.array([len(g) for g in graph], dtype=float)
    if b.max() > b.min():
        return (b - b.min()) / (b.max() - b.min())
    return np.full(L, 0.5)


def self_consistency_proxy(seq: str, wt: str, probs, graph=None, ca=None,
                           burial=None) -> Dict:
    """Self-consistency PROXY -- explicitly not structure validation.

    Combines (weights 0.45/0.30/0.25): mean logp under the original probs
    (normalised against uniform), neighbour compatibility, and predicted
    burial consistency (hydrophobic residues at buried positions, polar at
    exposed ones; burial from neighbour degree or a supplied count array).
    A high value only says the sequence agrees with the inputs it was
    sampled from.  It does not predict a fold, pLDDT, stability, or
    function, and must never be presented as folding validation.
    """
    p = _validate_probs(probs, wt)
    if graph is None:
        graph = neighbour_graph(ca=ca, length=len(wt))
    idx = [AA_INDEX.get(a, -1) for a in seq]
    logps = [math.log(p[i, idx[i]]) for i in range(len(seq)) if idx[i] >= 0]
    mean_logp = float(np.mean(logps)) if logps else float("-inf")
    logp_norm = float(np.clip((mean_logp + math.log(20)) / math.log(20), 0, 1)) \
        if logps else 0.0
    compat = neighbour_compatibility(seq, graph)
    compat_norm = float((math.tanh(2.0 * compat) + 1.0) / 2.0)
    bnorm = _burial_norm(graph, burial, len(wt))
    hydro01 = 1.0 / (1.0 + np.exp(-_HYDRO / 1.5))     # P(hydrophobic-like)
    agree = [bnorm[i] * hydro01[idx[i]] + (1 - bnorm[i]) * (1 - hydro01[idx[i]])
             for i in range(len(seq)) if idx[i] >= 0]
    burial_consistency = float(np.mean(agree)) if agree else 0.0
    proxy = 0.45 * logp_norm + 0.30 * compat_norm + 0.25 * burial_consistency
    return dict(proxy=float(proxy), label=PROXY_LABEL,
                mean_logp=mean_logp, logp_component=logp_norm,
                neighbour_compatibility=compat,
                compatibility_component=compat_norm,
                burial_consistency=burial_consistency,
                warning=UNVALIDATED_WARNING)


def score_design(seq: str, wt: str, probs, graph=None, ca=None,
                 burial=None) -> Dict:
    """Score one candidate: identity, mutations, mean logp under the
    ORIGINAL probs, neighbour compatibility, self-consistency proxy."""
    if len(seq) != len(wt):
        raise ValueError("design and wt must have the same length")
    p = _validate_probs(probs, wt)
    if graph is None:
        graph = neighbour_graph(ca=ca, length=len(wt))
    proxy = self_consistency_proxy(seq, wt, p, graph=graph, burial=burial)
    mutations = int(sum(a != b for a, b in zip(seq, wt)))
    return dict(
        sequence=seq,
        identity=float(np.mean([a == b for a, b in zip(seq, wt)])) if wt else 0.0,
        mutations=mutations,
        mean_logp=proxy["mean_logp"],
        neighbour_compatibility=proxy["neighbour_compatibility"],
        self_consistency_proxy=proxy["proxy"],
        proxy_label=PROXY_LABEL,
        burial_consistency=proxy["burial_consistency"],
    )


def score_designs(designs: Sequence[str], wt: str, probs, graph=None,
                  ca=None, burial=None) -> List[Dict]:
    if graph is None:
        graph = neighbour_graph(ca=ca, length=len(wt))
    return [score_design(d, wt, probs, graph=graph, burial=burial)
            for d in designs]


def comparison_table(candidates, wt: str, probs, graph=None, ca=None,
                     burial=None, sort_by: str = "self_consistency_proxy") -> List[Dict]:
    """Comparison-table rows (list of dicts, ready for st.dataframe /
    pandas) for candidate sequences or sampler metadata dicts."""
    seqs = [c["sequence"] if isinstance(c, Mapping) else str(c)
            for c in candidates]
    rows = score_designs(seqs, wt, probs, graph=graph, ca=ca, burial=burial)
    if sort_by in ("self_consistency_proxy", "mean_logp",
                   "neighbour_compatibility", "identity"):
        rows.sort(key=lambda r: r[sort_by], reverse=True)
    elif sort_by == "mutations":
        rows.sort(key=lambda r: r["mutations"])
    for rank, row in enumerate(rows, 1):
        row["rank"] = rank
    return rows


def pairwise_identity(designs: Sequence[str]) -> float:
    """Mean pairwise sequence identity between designs (diversity =
    1 - this).  1.0 for fewer than two designs."""
    if len(designs) < 2:
        return 1.0
    arr = np.array([[AA_INDEX.get(a, -1) for a in d] for d in designs])
    same = (arr[:, None, :] == arr[None, :, :]).mean(axis=2)
    iu = np.triu_indices(len(designs), k=1)
    return float(same[iu].mean())


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------
def _sample_position(rng, logits: np.ndarray, allowed_row: np.ndarray) -> int:
    z = np.where(allowed_row, logits, -np.inf)
    z = z - z.max()
    q = np.exp(z)
    q /= q.sum()
    return int(rng.choice(20, p=q))


def _enforce_max_mutations(seq_idx: List[int], wt_idx: List[int],
                           p: np.ndarray, fixed_set, max_mutations) -> List[int]:
    """Revert lowest-confidence mutations to WT until within the cap.
    Confidence of a mutation = log p(mut) - log p(wt) at that position."""
    if max_mutations is None:
        return seq_idx
    muts = [i for i in range(len(seq_idx))
            if i not in fixed_set and wt_idx[i] >= 0 and seq_idx[i] != wt_idx[i]]
    excess = len(muts) - int(max_mutations)
    if excess <= 0:
        return seq_idx
    muts.sort(key=lambda i: math.log(p[i, seq_idx[i]]) - math.log(p[i, wt_idx[i]]))
    for i in muts[:excess]:
        seq_idx[i] = wt_idx[i]
    return seq_idx


def sample_masked_refinement(
        probs, wt: str, n_designs: int = 10, temperature: float = 0.3,
        rounds: int = 5, remask_fraction: float = 0.25,
        remask_strategy: str = "mixed", fixed: Iterable[int] = (),
        seed: int = 37, ca=None, neighbours=None, graph=None,
        neighbour_weight: float = 1.5, diversity_weight: float = 0.0,
        wt_identity_penalty: float = 0.0, omit_global: str = "",
        omit_per_position=None, max_mutations: Optional[int] = None,
        burial=None, return_metadata: bool = False):
    """Iterative masked-refinement sampler (heuristic; see module docstring).

    Each design starts as an independent-position sample, then ``rounds``
    refinement rounds remask a ``remask_fraction`` subset of non-fixed
    positions -- ``low_confidence`` (lowest original-prob of the current
    residue), ``random``, or ``mixed`` (half each) -- and resample them
    sequentially (random order) from

        logits = log p(aa) / temperature
                 + neighbour_weight * mean pair-compatibility with the
                   current neighbour residues and with the neighbours'
                   probability distributions
                 - diversity_weight * (fraction of previous designs
                   with this aa at this position)
                 - wt_identity_penalty * [aa == wild type]

    Fixed positions are held at wild type exactly (fixed wins over omit
    constraints).  ``max_mutations`` is a hard cap enforced by reverting
    lowest-confidence mutations.  Same seed + same inputs = same designs.

    Returns a list of sequences, or ``(sequences, metadata)`` when
    ``return_metadata`` -- metadata dicts carry method/rounds/seed/scores
    for provenance display and FASTA export.
    """
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    if n_designs < 1:
        raise ValueError("n_designs must be >= 1")
    if rounds < 0:
        raise ValueError("rounds must be >= 0")
    if not (0.0 < remask_fraction <= 1.0):
        raise ValueError("remask_fraction must be in (0, 1]")
    if remask_strategy not in ("low_confidence", "random", "mixed"):
        raise ValueError("remask_strategy must be low_confidence, random, or mixed")
    if max_mutations is not None and max_mutations < 0:
        raise ValueError("max_mutations must be >= 0")

    p = _validate_probs(probs, wt)
    L = len(wt)
    wt_idx = [AA_INDEX.get(a, -1) for a in wt]
    fixed_set = {int(i) for i in fixed if 0 <= int(i) < L}
    allowed = _allowed_mask(L, omit_global, omit_per_position)
    if graph is None:
        graph = neighbour_graph(ca=ca, neighbours=neighbours, length=L)
    expected = _expected_compatibility(p, graph)
    logp = np.log(p)
    rng = np.random.default_rng(seed)

    designs: List[str] = []
    prev_counts = np.zeros((L, 20))          # for between-design diversity

    for _ in range(n_designs):
        diversity_pen = (diversity_weight * prev_counts / len(designs)
                         if designs and diversity_weight else 0.0)

        def position_logits(i, seq_idx):
            logits = logp[i] / temperature + neighbour_weight * 0.5 * expected[i]
            nbrs = [j for j in graph[i] if seq_idx[j] >= 0]
            if nbrs:
                actual = _PAIR[:, [seq_idx[j] for j in nbrs]].mean(axis=1)
                logits = logits + neighbour_weight * 0.5 * actual
            if diversity_weight and designs:
                logits = logits - diversity_pen[i]
            if wt_identity_penalty and wt_idx[i] >= 0:
                logits = logits.copy()
                logits[wt_idx[i]] -= wt_identity_penalty
            return logits

        # Initial independent-position sample (no neighbour conditioning:
        # seq_idx starts all-masked, so only the probs-derived expected
        # term is active; use pure probs for a clean independent start).
        seq_idx = [-1] * L
        for i in range(L):
            if i in fixed_set:
                seq_idx[i] = wt_idx[i]
            else:
                logits = logp[i] / temperature
                if diversity_weight and designs:
                    logits = logits - diversity_pen[i]
                if wt_identity_penalty and wt_idx[i] >= 0:
                    logits = logits.copy()
                    logits[wt_idx[i]] -= wt_identity_penalty
                seq_idx[i] = _sample_position(rng, logits, allowed[i])
        seq_idx = _enforce_max_mutations(seq_idx, wt_idx, p, fixed_set,
                                         max_mutations)

        free = [i for i in range(L) if i not in fixed_set]
        for _round in range(rounds):
            if not free:
                break
            k = max(1, int(round(remask_fraction * len(free))))
            if remask_strategy == "random":
                chosen = list(rng.choice(free, size=min(k, len(free)),
                                         replace=False))
            else:
                conf = np.array([p[i, seq_idx[i]] if seq_idx[i] >= 0 else 0.0
                                 for i in free])
                order = [free[i] for i in np.argsort(conf)]   # lowest first
                if remask_strategy == "low_confidence":
                    chosen = order[:k]
                else:  # mixed: half lowest-confidence, half random rest
                    half = max(1, k // 2)
                    chosen = order[:half]
                    rest = order[half:]
                    if rest and k > half:
                        chosen += list(rng.choice(
                            rest, size=min(k - half, len(rest)), replace=False))
            rng.shuffle(chosen)
            for i in chosen:
                seq_idx[i] = _sample_position(
                    rng, position_logits(i, seq_idx), allowed[i])
            seq_idx = _enforce_max_mutations(seq_idx, wt_idx, p, fixed_set,
                                             max_mutations)

        seq = "".join(wt[i] if i in fixed_set or seq_idx[i] < 0
                      else AA[seq_idx[i]] for i in range(L))
        designs.append(seq)
        for i, a in enumerate(seq):
            if a in AA_INDEX:
                prev_counts[i, AA_INDEX[a]] += 1

    if not return_metadata:
        return designs
    scores = score_designs(designs, wt, p, graph=graph, burial=burial)
    metadata = [dict(sc, method=METHOD_LABEL, rounds=rounds,
                     remask_fraction=remask_fraction,
                     remask_strategy=remask_strategy,
                     temperature=temperature, seed=seed,
                     neighbour_weight=neighbour_weight,
                     diversity_weight=diversity_weight,
                     wt_identity_penalty=wt_identity_penalty,
                     fixed_positions=sorted(fixed_set),
                     max_mutations=max_mutations,
                     warning=UNVALIDATED_WARNING)
                for sc in scores]
    return designs, metadata


def sample_independent(probs, wt: str, n_designs: int = 10,
                       temperature: float = 0.3, fixed: Iterable[int] = (),
                       seed: int = 37, omit_global: str = "",
                       omit_per_position=None,
                       max_mutations: Optional[int] = None,
                       diversity_weight: float = 0.0,
                       wt_identity_penalty: float = 0.0) -> List[str]:
    """Independent-position baseline with the same constraints (rounds=0,
    no neighbour term).  Equivalent in spirit to protein_core.sample_designs
    plus omit/max-mutation/diversity constraints."""
    return sample_masked_refinement(
        probs, wt, n_designs=n_designs, temperature=temperature, rounds=0,
        fixed=fixed, seed=seed, neighbour_weight=0.0,
        diversity_weight=diversity_weight,
        wt_identity_penalty=wt_identity_penalty, omit_global=omit_global,
        omit_per_position=omit_per_position, max_mutations=max_mutations)


# ---------------------------------------------------------------------------
# FASTA export with provenance
# ---------------------------------------------------------------------------
def format_fasta(designs, wt: Optional[str] = None, probs=None,
                 prefix: str = "design", method: str = METHOD_LABEL,
                 rounds: Optional[int] = None, seed: Optional[int] = None,
                 temperature: Optional[float] = None, graph=None, ca=None,
                 include_wt: bool = False, wrap: int = 60) -> str:
    """FASTA with provenance headers.  Every header carries the method,
    rounds/seed/temperature when known, scores when wt+probs are given,
    and the unvalidated-candidate warning.  Accepts sequences or sampler
    metadata dicts (whose own method/rounds/seed take precedence)."""
    lines: List[str] = []
    if include_wt and wt:
        lines.append(f">{prefix}_wildtype")
        lines += [wt[i:i + wrap] for i in range(0, len(wt), wrap)]
    for n, cand in enumerate(designs, 1):
        meta = cand if isinstance(cand, Mapping) else {}
        seq = meta.get("sequence", cand)
        fields = [f"method={meta.get('method', method)}"]
        r = meta.get("rounds", rounds)
        if r is not None:
            fields.append(f"rounds={r}")
        s = meta.get("seed", seed)
        if s is not None:
            fields.append(f"seed={s}")
        t = meta.get("temperature", temperature)
        if t is not None:
            fields.append(f"temperature={t}")
        if wt and probs is not None and "identity" not in meta:
            meta = {**meta, **score_design(seq, wt, probs, graph=graph, ca=ca)}
        for key in ("identity", "mean_logp", "neighbour_compatibility",
                    "mutations", "self_consistency_proxy"):
            if key in meta:
                v = meta[key]
                fields.append(f"{key}={v:.4f}" if isinstance(v, float)
                              else f"{key}={v}")
        fields.append("WARNING=unvalidated_candidate_not_folding_validated")
        lines.append(f">{prefix}_{n} " + " ".join(fields))
        lines += [seq[i:i + wrap] for i in range(0, len(seq), wrap)]
    return "\n".join(lines) + ("\n" if lines else "")


designs_to_fasta = format_fasta
