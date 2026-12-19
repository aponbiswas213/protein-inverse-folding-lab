"""Pure-NumPy inference for the Round-4 scaled own GNN (L1, v2).

No torch at runtime. Asset: assets/gnn_weights_v2.npz, exported verbatim
from layers/round4/L1_ownmodel/weights/own_gnn_scaled_r4_state_dict.npz
plus provenance arrays (see PROVENANCE / the asset's provenance_json).

Architecture (layers/round4/L1_ownmodel/scripts/train.py:make_gnn):
  node encoder Linear(25->80) + exact GELU (dropout is identity at eval)
  3 message layers: m = GELU(W_h h[src] + W_e edge27); agg = sum_dst(m)/24
    (deg is the training k=24 even for proteins shorter than 25 residues,
     matching gnn_predict(deg=K) in training); h = LayerNorm(h + MLP([h,agg]))
    with update MLP Linear(160->80) + GELU + Linear(80->80)
  head Linear(80->80) + GELU + Linear(80->20)
Node features: the same 25 backbone-geometry features as training
(build_features.py:features_for). Edges: k=24 nearest-CA directed graph,
27 features (build_features.py:build_graph). Backbone N/CA/C only; no side
chains, no neighbour identities -- p(AA | backbone geometry).

Held-out performance (cluster split, pLDDT>=70 labels): test top-1 18.81%,
top-5 55.48% (295 proteins / 49,759 kept residues). This is NOT comparable
head-to-head with the v1 asset (assets/gnn_weights.npz, hidden 48, 2 layers,
26,180 params, trained on 705 proteins, 19.8% on its easier Round-2
validation split): v2 saw 3,223 proteins and was tested on a harder
cluster-held-out set. See PROVENANCE.

Usage:
  from gnn_v2_inference import gnn_v2_probs
  probs = gnn_v2_probs(parsed)          # parsed: legacy dict with
                                        #   "backbone" (L,4,3) N,CA,C,O
                                        #   and "ca" (L,3); returns (L,20)
  probs = gnn_v2_probs(backbone_array)  # or pass the (L,4,3) array directly
Columns are in ALPHABET order. These are own-GNN probabilities: the L3
ddG / L6 macro guards must keep rejecting them as a log-odds source
(source tag "own_gnn"), exactly as for v1.
"""
import json
import math
import os

import numpy as np

ALPHABET = "ACDEFGHIKLMNPQRSTVWY"
_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WEIGHTS = os.path.join(_HERE, "assets", "gnn_weights_v2.npz")

PROVENANCE = {
    "model": "own_gnn_scaled_r4 (Round 4 L1 scaled GNN)",
    "evidence": "internal",
    "probs_source": "own_gnn",
    "architecture": "25->80 encoder; 3 message layers (factorised GELU, "
                    "k=24 nearest CA, mean aggregate deg=24, residual+"
                    "LayerNorm, update MLP 160->80->80); head 80->80->20",
    "parameters": 94900,
    "training_proteins": 3223,
    "split": "4-mer Jaccard >=0.02 cluster split 80/10/10 "
             "(2614 train / 314 val / 295 test proteins)",
    "test_top1": 0.1881,
    "test_top5": 0.5548,
    "test_residues_kept_plddt70": 49759,
    "val_top1": 0.1863,
    "asset": "assets/gnn_weights_v2.npz",
    "v1_asset_for_comparison": "assets/gnn_weights.npz (hidden 48, 2 layers, "
                               "26,180 params, 705 training proteins, "
                               "19.8% top-1 on the easier Round-2 val split; "
                               "app k=20)",
}

def _erf(x):
    """Vectorised erf, Abramowitz & Stegun 7.1.26 (|error| <= 1.5e-7).
    np.vectorize(math.erf) is exact but ~100x slower on edge matrices
    (L*24 x 80 per layer); this keeps parity at float32 noise level."""
    sign = np.sign(x)
    ax = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741
                + t * (-1.453152027 + t * 1.061405429))))
    return sign * (1.0 - poly * np.exp(-ax * ax))


def _gelu(x):
    """Exact-form GELU, as torch nn.GELU() default (not the tanh
    approximation protein_core._gelu uses for v1); erf via _erf above."""
    return 0.5 * x * (1.0 + _erf(x / math.sqrt(2.0)))


def _lin(x, w, b):
    return x @ w.T + b


def _layernorm(x, w, b, eps=1e-5):
    mu = x.mean(1, keepdims=True)
    var = x.var(1, keepdims=True)  # population variance, as torch LayerNorm
    return (x - mu) / np.sqrt(var + eps) * w + b


# --------------------------------------------------------------------------
# Features / graph: identical definitions to Round-4 training
# (layers/round4/L1_ownmodel/scripts/build_features.py), with padding only
# where training proteins (length 80-300) never needed it (L < 9).
# --------------------------------------------------------------------------
def features25(ca):
    """25 node features from CA coords (L,3). Returns (X float32 (L,25),
    neigh10 int (L,)) where neigh10 = CA neighbours <10A, |i-j|>1."""
    ca = np.asarray(ca, dtype=np.float64)
    if ca.ndim != 2 or ca.shape[1] != 3 or len(ca) < 2:
        raise ValueError(f"ca must be (L,3) with L>=2, got shape {ca.shape}")
    L = len(ca)
    d = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=2)
    idx = np.arange(L)
    sep = np.abs(idx[:, None] - idx[None, :])
    far = sep > 1
    counts = {r: ((d < r) & far).sum(1).astype(float)
              for r in (6, 8, 10, 12, 14)}
    nn = np.sort(np.where(far, d, np.inf), axis=1)[:, :8]
    if nn.shape[1] < 8:  # L<8: training never saw this; pad like inf->30
        nn = np.hstack([nn, np.full((L, 8 - nn.shape[1]), np.inf)])
    nn = np.where(np.isfinite(nn), nn, 30.0)
    contacts = (d < 10) & far
    nc = contacts.sum(1)
    mean_sep = np.where(nc > 0,
                        (sep * contacts).sum(1) / np.maximum(nc, 1), 0.0)
    density = (np.exp(-(d / 8.0) ** 2) * far).sum(1)
    centroid = ca.mean(0)
    rg = np.sqrt(((ca - centroid) ** 2).sum(1).mean()) + 1e-6
    dist_cent = np.linalg.norm(ca - centroid, axis=1) / rg
    angle = np.full(L, 1.9)
    if L > 2:
        v1, v2 = ca[:-2] - ca[1:-1], ca[2:] - ca[1:-1]
        cosang = (np.einsum("ij,ij->i", v1, v2)
                  / (np.linalg.norm(v1, axis=1)
                     * np.linalg.norm(v2, axis=1) + 1e-9))
        angle[1:-1] = np.arccos(np.clip(cosang, -1, 1))
    tors = np.zeros(L)
    if L > 4:
        b1 = ca[1:-2] - ca[0:-3]
        b2 = ca[2:-1] - ca[1:-2]
        b3 = ca[3:] - ca[2:-1]
        n1, n2 = np.cross(b1, b2), np.cross(b2, b3)
        tors[2:-1] = np.arctan2(
            np.einsum("ij,ij->i",
                      np.cross(n1, b2 / (np.linalg.norm(b2, axis=1,
                                                        keepdims=True)
                                         + 1e-9)), n2),
            np.einsum("ij,ij->i", n1, n2) + 1e-9)

    def dd(k):
        out = np.full(L, 15.0)
        if L > k:
            out[:L - k] = d[idx[:L - k], idx[:L - k] + k]
        return out

    # anisotropy: eigenvalue ratios of neighbour-cloud covariance (contacts)
    C = contacts.astype(np.float64)
    n_safe = np.maximum(nc, 1)
    mean_nb = (C @ ca) / n_safe[:, None]
    outer = np.einsum("ij,ik->ijk", ca, ca)
    s2 = np.einsum("ij,jkl->ikl", C, outer) / n_safe[:, None, None]
    cov = s2 - np.einsum("ij,ik->ijk", mean_nb, mean_nb)
    ev = np.linalg.eigvalsh(cov)[:, ::-1]  # descending
    an1 = np.where(nc >= 4, ev[:, 1] / (ev[:, 0] + 1e-9), 1.0)
    an2 = np.where(nc >= 4, ev[:, 2] / (ev[:, 0] + 1e-9), 1.0)
    X = np.column_stack([counts[r] for r in (6, 8, 10, 12, 14)]
                        + [nn[:, i] for i in range(8)]
                        + [mean_sep, density, angle, np.cos(tors),
                           np.sin(tors), dd(2), dd(3), dd(4), dist_cent,
                           idx / max(L - 1, 1), an1, an2])
    assert X.shape == (L, 25), X.shape
    return X.astype(np.float32), counts[10].astype(int)


def build_graph(coords, k=24):
    """k-nearest-CA directed graph, 27 edge features (training definition).

    coords: (L,4,3) N,CA,C,O (O unused) or (L,3,3) N,CA,C.
    Returns (src, dst, edge float32 (L*kk,27), kk) with kk=min(k, L-1).
    Note: training cached edges as float16; recomputing here in float64->
    float32 differs from the cache by float16 rounding only (~1e-3 relative
    on edge features), which the parity check bounds."""
    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim != 3 or coords.shape[1] < 3 or coords.shape[2] != 3 \
            or len(coords) < 2:
        raise ValueError(
            f"backbone coords must be (L,>=3,3) with L>=2, got {coords.shape}")
    L = len(coords)
    ca = coords[:, 1]
    d = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=2)
    np.fill_diagonal(d, np.inf)
    kk = min(k, L - 1)
    nbr = np.argpartition(d, kk - 1, axis=1)[:, :kk]
    order = np.argsort(np.take_along_axis(d, nbr, axis=1), axis=1)
    nbr = np.take_along_axis(nbr, order, axis=1)
    dst = np.repeat(np.arange(L), kk)
    src = nbr.reshape(-1)
    # local frames from N,CA,C (build_features.local_frames)
    v1 = coords[:, 0] - coords[:, 1]
    v2 = coords[:, 2] - coords[:, 1]
    v1 /= np.linalg.norm(v1, axis=1, keepdims=True) + 1e-9
    v2 /= np.linalg.norm(v2, axis=1, keepdims=True) + 1e-9
    m = v1 + v2
    m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-9
    n = np.cross(v1, v2)
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
    t = np.cross(n, m)
    frames = np.stack([m, n, t], axis=1)
    delta = ca[src] - ca[dst]
    dist = np.linalg.norm(delta, axis=1) + 1e-9
    direction = np.einsum("eai,ei->ea", frames[dst], delta / dist[:, None])
    pair = np.stack([np.exp(-(np.linalg.norm(
        coords[dst, a] - coords[src, b], axis=1) / 8.0) ** 2)
        for a in range(3) for b in range(3)], axis=1)
    align = np.einsum("eai,eai->ea", frames[dst], frames[src])
    sep = (src - dst).astype(np.float64)
    sep_feats = [np.clip(sep, -32, 32) / 32.0,
                 np.log1p(np.abs(sep)) / math.log(401)]
    for s in (-4, -3, -2, -1, 1, 2, 3, 4):
        sep_feats.append((sep == s).astype(np.float64))
    edge = np.concatenate([direction, (dist / 10.0)[:, None],
                           np.exp(-(dist / 6.0) ** 2)[:, None], pair, align,
                           np.stack(sep_feats, axis=1)], axis=1)
    assert edge.shape[1] == 27
    return src.astype(np.int64), dst.astype(np.int64), \
        edge.astype(np.float32), kk


# --------------------------------------------------------------------------
# Weights + forward pass
# --------------------------------------------------------------------------
_CACHE = {}


def load_weights(path=None):
    """Load (and cache) a GNN weight asset. Supports the v2 naming
    (upd.<layer>.*) and the v1 naming (upd_mlps.<layer>.*) so the two
    assets can be compared through one forward pass."""
    path = os.path.abspath(path or DEFAULT_WEIGHTS)
    if path not in _CACHE:
        with np.load(path, allow_pickle=False) as z:
            w = {k: z[k] for k in z.files}
        layers = 0
        while f"msg_h.{layers}.weight" in w:
            layers += 1
        if layers == 0 or "mu" not in w or "sd" not in w:
            raise ValueError(f"{path} is not a recognised own-GNN asset")
        upd_prefix = "upd" if "upd.0.0.weight" in w else "upd_mlps"
        prov = None
        if "provenance_json" in w:
            try:
                prov = json.loads(str(w["provenance_json"]))
            except Exception:
                prov = None
        _CACHE[path] = dict(weights=w, layers=layers,
                            hidden=int(w["encoder.0.weight"].shape[0]),
                            upd_prefix=upd_prefix, provenance=prov, path=path)
    return _CACHE[path]


def logits_from_features(X, src, dst, edge, weights=None, deg=24):
    """Forward pass from prebuilt node features / graph (the exact path
    training evaluation used: X standardised by mu/sd, agg divided by
    deg=k=24 regardless of actual neighbour count)."""
    bundle = load_weights(weights) if not isinstance(weights, dict) \
        else weights
    W = bundle["weights"]
    x = (np.asarray(X, dtype=np.float32) - W["mu"]) / W["sd"]
    src = np.asarray(src, dtype=np.int64)
    dst = np.asarray(dst, dtype=np.int64)
    edge = np.asarray(edge, dtype=np.float32)
    h = _gelu(_lin(x, W["encoder.0.weight"], W["encoder.0.bias"]))
    for li in range(bundle["layers"]):
        m = _gelu(_lin(h, W[f"msg_h.{li}.weight"], W[f"msg_h.{li}.bias"])[src]
                  + _lin(edge, W[f"msg_e.{li}.weight"],
                         W[f"msg_e.{li}.bias"]))
        agg = np.zeros_like(h)
        np.add.at(agg, dst, m)
        agg = agg / float(deg)
        p = bundle["upd_prefix"]
        upd = _lin(_gelu(_lin(np.concatenate([h, agg], axis=1),
                              W[f"{p}.{li}.0.weight"], W[f"{p}.{li}.0.bias"])),
                   W[f"{p}.{li}.3.weight"], W[f"{p}.{li}.3.bias"])
        h = _layernorm(h + upd, W[f"norms.{li}.weight"],
                       W[f"norms.{li}.bias"])
    return _lin(_gelu(_lin(h, W["head.0.weight"], W["head.0.bias"])),
                W["head.3.weight"], W["head.3.bias"])


def _backbone_and_ca(parsed):
    if isinstance(parsed, dict):
        backbone = parsed.get("backbone")
        if backbone is None:
            raise ValueError(
                "parsed dict has no 'backbone' (L,4,3) N,CA,C,O array; "
                "the scaled GNN needs backbone frames, CA alone is not "
                "enough (library assets store backbone=None -- use their "
                "precomputed ProteinMPNN probs instead)")
        backbone = np.asarray(backbone, dtype=np.float64)
        ca = np.asarray(parsed["ca"], dtype=np.float64) \
            if parsed.get("ca") is not None else backbone[:, 1]
        return backbone, ca
    backbone = np.asarray(parsed, dtype=np.float64)
    return backbone, backbone[:, 1]


def gnn_v2_logits(parsed, weights=None):
    """(L,20) logits in ALPHABET order from a parsed legacy dict or a
    backbone (L,4,3) array."""
    backbone, ca = _backbone_and_ca(parsed)
    X, _ = features25(ca)
    src, dst, edge, _kk = build_graph(backbone, k=24)
    return logits_from_features(X, src, dst, edge, weights=weights, deg=24)


def gnn_v2_probs(parsed, weights=None):
    """(L,20) p(AA | backbone) in ALPHABET order; rows sum to 1.
    Drop-in shape-compatible with protein_core.gnn_probs(parsed)."""
    logits = gnn_v2_logits(parsed, weights=weights)
    e = np.exp(logits - logits.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)
