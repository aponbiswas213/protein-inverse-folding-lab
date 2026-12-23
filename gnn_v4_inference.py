"""Pure-NumPy inference for own-GNN v4 (Round 6): v3 geometry encoder
with neighbour-subset TTA + autoregressive neighbour-identity decoder
ensemble.

Why TTA: v3 was trained seeing a random 12 of 24 neighbours but first
evaluated/shipped seeing all 24; that mismatch cost ~2 pp top-1
(validation 22.92% full-24 vs 24.99% TTA4). v4 averages encoder
embeddings/probs over 4 deterministic 12-of-24 rank subsets, matching
the training regime.

Decoder (original code; idea cf. Dauparas et al., Science 2022,
ProteinMPNN random-order autoregressive decoding; MaskGIT-style
confidence rounds, Chang et al. 2022; no ProteinMPNN code/weights):
starts from backbone alone, commits most-confident positions over
10 rounds conditioned only on already-decoded neighbours, then one
refinement pass. Two decoder variants (corruption 0.15 seed 37 /
0.35 seed 38) are ensembled. True identities are never read.

Held-out (same cluster split as v2/v3, pLDDT>=70, 49,759 residues):
validation free-running top-1 28.57% / top-5 67.27% / log-loss 2.287;
test (single evaluation, chosen on validation) top-1 28.60% /
top-5 67.45% / log-loss 2.282 vs v3 23.79% / 60.47% / 2.486
(paired diff +4.80 pp, 95% CI [+4.41, +5.21]).
probs_source stays "own_gnn": DeltaDeltaG/macro guards keep rejecting
these probabilities as a log-odds source.
"""
import json
import os

import numpy as np

from gnn_v2_inference import (_backbone_and_ca, _gelu, _layernorm, _lin,
                              load_weights)
from gnn_v3_inference import build_graph65, features33

_HERE = os.path.dirname(os.path.abspath(__file__))
ENCODER_WEIGHTS = os.path.join(_HERE, "assets", "gnn_weights_v3.npz")
DECODER_WEIGHTS = os.path.join(_HERE, "assets", "gnn_weights_v4_decoder.npz")
PROVENANCE = {
    "model": "own_gnn_v4 (Round 6: v3 encoder TTA4 + AR decoder ensemble)",
    "evidence": "internal",
    "probs_source": "own_gnn",
    "architecture": "v3big encoder averaged over 4x 12-of-24 neighbour "
                    "subsets; 2x decoder MLP (311->256->256->20, learned "
                    "AA embeddings, rank/distance-weighted known-"
                    "neighbour context), 10 confidence rounds + refine",
    "parameters": 321940 + 2 * 153364,
    "training_proteins": 3223,
    "split": "4-mer Jaccard cluster split (2614/314/295), same as v2/v3",
    "val_top1": 0.2857, "val_top5": 0.6727, "val_logloss": 2.2869,
    "test_top1": 0.2860, "test_top5": 0.6745, "test_logloss": 2.2823,
    "test_residues_kept_plddt70": 49759,
    "vs_v3_diff_top1": 0.0480, "vs_v3_diff_top1_ci95": [0.0441, 0.0521],
    "vs_v3_diff_top5": 0.0698, "vs_v3_diff_top5_ci95": [0.0653, 0.0742],
    "asset": "assets/gnn_weights_v4_decoder.npz (+ v3 encoder asset)",
    "limitations": "AlphaFold-derived training structures; decoder "
                   "trained on frozen encoder; designs unvalidated; "
                   "far below ProteinMPNN",
}
_CACHE = {}


def _decoder_weights(path=None):
    path = os.path.abspath(path or DECODER_WEIGHTS)
    if path not in _CACHE:
        with np.load(path, allow_pickle=False) as z:
            _CACHE[path] = {k: z[k] for k in z.files}
    return _CACHE[path]


def _encoder_h_probs(X, src, dst, edge, kk, subsets=4):
    """TTA-averaged encoder embedding h, v3 probs, standardised X."""
    bundle = load_weights(ENCODER_WEIGHTS)
    W = bundle["weights"]
    x = (np.asarray(X, dtype=np.float32) - W["mu"]) / W["sd"]
    L = len(x)
    src_r = src.reshape(L, kk); dst_r = dst.reshape(L, kk)
    edge_r = edge.reshape(L, kk, edge.shape[1])
    h_sum = p_sum = None
    for s in range(1, subsets + 1):
        rng = np.random.default_rng(s * 10000)
        pick = np.sort(rng.choice(kk, size=min(12, kk), replace=False))
        src_s = src_r[:, pick].reshape(-1)
        dst_s = dst_r[:, pick].reshape(-1)
        edge_s = edge_r[:, pick].reshape(-1, edge.shape[1])
        h = _gelu(_lin(x, W["encoder.0.weight"], W["encoder.0.bias"]))
        for li in range(bundle["layers"]):
            m = _gelu(_lin(h, W[f"msg_h.{li}.weight"],
                           W[f"msg_h.{li}.bias"])[src_s]
                      + _lin(edge_s, W[f"msg_e.{li}.weight"],
                             W[f"msg_e.{li}.bias"]))
            agg = np.zeros_like(h)
            np.add.at(agg, dst_s, m)
            agg = agg / 24.0
            upd = _lin(_gelu(_lin(np.concatenate([h, agg], axis=1),
                                  W[f"upd.{li}.0.weight"],
                                  W[f"upd.{li}.0.bias"])),
                       W[f"upd.{li}.3.weight"], W[f"upd.{li}.3.bias"])
            h = _layernorm(h + upd, W[f"norms.{li}.weight"],
                           W[f"norms.{li}.bias"])
        logits = _lin(_gelu(_lin(h, W["head.0.weight"], W["head.0.bias"])),
                      W["head.3.weight"], W["head.3.bias"])
        e = np.exp(logits - logits.max(1, keepdims=True))
        p = e / e.sum(1, keepdims=True)
        h_sum = h if h_sum is None else h_sum + h
        p_sum = p if p_sum is None else p_sum + p
    return h_sum / subsets, p_sum / subsets, x


def _decoder_probs(W, prefix, feats_base, src, dst, ew, known, known_aa):
    emb = W[f"{prefix}aa_emb.weight"]
    kw = ew * known[src]
    msg = emb[known_aa[src]] * kw[:, None]
    ctx = np.zeros((len(feats_base), emb.shape[1]), dtype=np.float32)
    np.add.at(ctx, dst, msg)
    wsum = np.zeros(len(feats_base), dtype=np.float32)
    np.add.at(wsum, dst, kw)
    wtot = np.zeros(len(feats_base), dtype=np.float32)
    np.add.at(wtot, dst, ew)
    ctx = ctx / (wsum[:, None] + 0.5)
    feats = np.concatenate([feats_base, ctx,
                            (wsum / (wtot + 1e-6))[:, None],
                            np.log1p(wsum)[:, None]], axis=1)
    z = _gelu(_lin(feats, W[f"{prefix}mlp.0.weight"], W[f"{prefix}mlp.0.bias"]))
    z = _gelu(_lin(z, W[f"{prefix}mlp.3.weight"], W[f"{prefix}mlp.3.bias"]))
    logits = _lin(z, W[f"{prefix}mlp.6.weight"], W[f"{prefix}mlp.6.bias"])
    e = np.exp(logits - logits.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def gnn_v4_probs(parsed, rounds=10, refine=True):
    """(L,20) p(AA | backbone) in ALPHABET order; rows sum to 1.
    Free-running autoregressive decoding from backbone alone."""
    backbone, ca = _backbone_and_ca(parsed)
    L = len(ca)
    X, _ = features33(backbone, ca)
    src, dst, edge, kk = build_graph65(backbone, k=24)
    h, p_v3, x = _encoder_h_probs(X, src, dst, edge, kk)
    logp = np.log(np.maximum(p_v3, 1e-6)).astype(np.float32)
    feats_base = np.concatenate([h, x, logp], axis=1).astype(np.float32)
    rank = np.tile(np.arange(kk), L)
    ew = (np.exp(-rank / 8.0) * (0.2 + edge[:, 4])).astype(np.float32)
    W = _decoder_weights()
    known = np.zeros(L, dtype=bool)
    known_aa = np.zeros(L, dtype=np.int64)
    commit_probs = np.zeros((L, 20), dtype=np.float32)
    for r in range(rounds):
        p = np.mean([_decoder_probs(W, pre, feats_base, src, dst, ew,
                                    known, known_aa)
                     for pre in ("a_", "b_")], axis=0)
        idx = np.where(~known)[0]
        if len(idx) == 0:
            break
        quota = len(idx) if r == rounds - 1 else max(
            1, int(round(len(idx) / (rounds - r))))
        pick = idx[np.argsort(-p[idx].max(1))[:quota]]
        known[pick] = True
        known_aa[pick] = p[pick].argmax(1)
        commit_probs[pick] = p[pick]
    if refine:
        commit_probs = np.mean(
            [_decoder_probs(W, pre, feats_base, src, dst, ew,
                            known, known_aa) for pre in ("a_", "b_")],
            axis=0)
    return commit_probs
