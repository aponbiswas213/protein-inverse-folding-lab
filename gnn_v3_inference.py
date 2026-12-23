"""Pure-NumPy inference for the Round-5 own GNN (L1, v3).

Geometry upgrade over v2: 33 node features (25 v2 summaries + phi/psi/
omega dihedrals, pseudo-Cbeta burial, environment polarity) and 65 edge
features (27 v2 + RBF CA/CB distances, pseudo-Cbeta direction, full
relative frame rotation, sequence-separation Fourier). Backbone N/CA/C
only; no side chains, no neighbour identities. Original implementation;
feature definitions identical to training
(layers/round5/L1_ownmodel_v3/scripts/features_v3.py, copied below so
this module is self-contained for Streamlit deployment).

PROVENANCE below is filled from the round-5 results; probs_source tag
remains "own_gnn" so all DeltaDeltaG / macro guards keep rejecting
these probabilities as a log-odds source, exactly as for v2.
"""
import json
import os

import numpy as np

from gnn_v2_inference import (ALPHABET, _backbone_and_ca, build_graph,
                              features25, load_weights,
                              logits_from_features)

_HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WEIGHTS = os.path.join(_HERE, "assets", "gnn_weights_v3.npz")
PROVENANCE = {
    "model": "own_gnn_v3_v3big (Round 5 L1 geometry GNN)",
    "evidence": "internal",
    "probs_source": "own_gnn",
    "architecture": "node encoder 33->128 GELU; 4 message layers "
                    "factorised GELU(W_h h_j + W_e edge65), mean aggregate "
                    "over k=24 nearest CA (deg=24), residual+LayerNorm, "
                    "update MLP 256->128->128; head 128->128->20",
    "parameters": 321940,
    "training_proteins": 3223,
    "split": "4-mer Jaccard cluster split (2614 train / 314 val / "
             "295 test proteins), same as v2",
    "best_epoch": 15,
    "val_top1": 0.2292,
    "val_top5": 0.5991,
    "test_top1": 0.2379,
    "test_top5": 0.6047,
    "test_logloss": 2.4856,
    "test_residues_kept_plddt70": 49759,
    "vs_v2_diff_top1": 0.0498,
    "vs_v2_diff_top1_ci95": [0.0458, 0.0537],
    "vs_v2_diff_top5": 0.0499,
    "vs_v2_diff_top5_ci95": [0.0452, 0.0548],
    "asset": "assets/gnn_weights_v3.npz",
    "numpy_parity_max_prob_diff_vs_torch": 6.0e-07,
    "limitations": "AlphaFold-derived training structures; designs "
                   "unvalidated; far below ProteinMPNN",
}

import math
import numpy as np

NODE_EXTRA_NAMES = ['phi_cos', 'phi_sin', 'psi_cos', 'psi_sin',
                    'omega_cos', 'omega_sin', 'cb_neigh10', 'env_polarity']
EDGE_EXTRA_NAMES = ([f'rbf_ca_{i}' for i in range(16)]
                    + [f'rbf_cb_{i}' for i in range(8)]
                    + ['cb_dir_x', 'cb_dir_y', 'cb_dir_z']
                    + [f'rel_frame_{i}{j}' for i in range(3) for j in range(3)]
                    + ['sep_sin', 'sep_cos'])
RBF_CA_CENTERS = np.linspace(2.0, 22.0, 16)
RBF_CA_WIDTH = 1.5
RBF_CB_CENTERS = np.linspace(2.0, 20.0, 8)
RBF_CB_WIDTH = 2.0


def _unit(v):
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-9)


def pseudo_cb(coords):
    """coords (L,4,3) N,CA,C,O -> pseudo-Cbeta (L,3)."""
    n, ca, c = coords[:, 0], coords[:, 1], coords[:, 2]
    u, v = _unit(n - ca), _unit(c - ca)
    m = _unit(u + v)                    # bisector, points "inside" N-CA-C
    normal = _unit(np.cross(u, v))      # out of the N-CA-C plane
    # Cbeta sits opposite the bisector, tilted out of plane so that
    # N-CA-CB and C-CA-CB angles are roughly tetrahedral (~110 deg).
    direction = _unit(-0.82 * m + 0.57 * normal)
    return ca + 1.54 * direction


def local_frames(coords):
    """Same frame convention as round-4 build_features.local_frames."""
    v1 = _unit(coords[:, 0] - coords[:, 1])
    v2 = _unit(coords[:, 2] - coords[:, 1])
    m = _unit(v1 + v2)
    n = _unit(np.cross(v1, v2))
    t = np.cross(n, m)
    return np.stack([m, n, t], axis=1)  # (L,3,3) rows = frame axes


def _dihedral(p0, p1, p2, p3):
    b1, b2, b3 = p1 - p0, p2 - p1, p3 - p2
    n1 = _unit(np.cross(b1, b2))
    n2 = _unit(np.cross(b2, b3))
    m1 = np.cross(n1, _unit(b2))
    return np.arctan2(np.einsum('ij,ij->i', m1, n2),
                      np.einsum('ij,ij->i', n1, n2))


def node_extra(coords):
    L = len(coords)
    n, ca, c = coords[:, 0], coords[:, 1], coords[:, 2]
    out = np.zeros((L, 8), dtype=np.float64)
    if L > 2:
        phi = _dihedral(c[:-2], n[1:-1], ca[1:-1], c[1:-1])      # i=1..L-2
        out[1:-1, 0], out[1:-1, 1] = np.cos(phi), np.sin(phi)
        psi = _dihedral(n[:-2], ca[:-2], c[:-2], n[1:-1])        # i=0..L-3
        out[:-2, 2], out[:-2, 3] = np.cos(psi), np.sin(psi)
        omg = _dihedral(ca[:-1], c[:-1], n[1:], ca[1:])          # i=0..L-2
        out[:-1, 4], out[:-1, 5] = np.cos(omg), np.sin(omg)
    cb = pseudo_cb(coords)
    d_cb = np.linalg.norm(cb[:, None, :] - ca[None, :, :], axis=2)
    idx = np.arange(L)
    far = np.abs(idx[:, None] - idx[None, :]) > 1
    out[:, 6] = ((d_cb < 10.0) & far).sum(1) / 20.0
    d = np.linalg.norm(ca[:, None, :] - ca[None, :, :], axis=2)
    near = (d < 12.0) & far
    delta = ca[None, :, :] - ca[:, None, :]
    unit = delta / (d[:, :, None] + 1e-9)
    mean_dir = (unit * near[:, :, None]).sum(1) / np.maximum(near.sum(1), 1)[:, None]
    out[:, 7] = np.linalg.norm(mean_dir, axis=1)
    return out.astype(np.float32)


def edge_extra(coords, src, dst):
    ca = coords[:, 1]
    cb = pseudo_cb(coords)
    frames = local_frames(coords)
    dist_ca = np.linalg.norm(ca[src] - ca[dst], axis=1)
    dist_cb = np.linalg.norm(cb[src] - cb[dst], axis=1)
    rbf_ca = np.exp(-((dist_ca[:, None] - RBF_CA_CENTERS[None, :])
                      / RBF_CA_WIDTH) ** 2)
    rbf_cb = np.exp(-((dist_cb[:, None] - RBF_CB_CENTERS[None, :])
                      / RBF_CB_WIDTH) ** 2)
    to_cb = _unit(cb[src] - ca[dst])
    cb_dir = np.einsum('eai,ei->ea', frames[dst], to_cb)
    # relative rotation: src frame axes expressed in dst frame
    rel = np.einsum('eai,ebi->eab', frames[dst], frames[src]).reshape(-1, 9)
    sep = (src - dst).astype(np.float64)
    phase = np.log1p(np.abs(sep)) / math.log(401.0) * math.pi
    sep_f = np.stack([np.sin(phase) * np.sign(sep), np.cos(phase)], axis=1)
    edge = np.concatenate([rbf_ca, rbf_cb, cb_dir, rel, sep_f], axis=1)
    assert edge.shape[1] == 38, edge.shape
    return edge.astype(np.float32)


def features33(backbone, ca):
    X25, neigh10 = features25(ca)
    return np.hstack([X25, node_extra(np.asarray(backbone, dtype=np.float64))]), neigh10


def build_graph65(backbone, k=24):
    src, dst, edge27, kk = build_graph(backbone, k=k)
    extra = edge_extra(np.asarray(backbone, dtype=np.float64), src, dst)
    return src, dst, np.hstack([edge27, extra]), kk


def gnn_v3_logits(parsed, weights=None):
    backbone, ca = _backbone_and_ca(parsed)
    X, _ = features33(backbone, ca)
    src, dst, edge, _kk = build_graph65(backbone, k=24)
    bundle = load_weights(weights or DEFAULT_WEIGHTS) \
        if not isinstance(weights, dict) else weights
    return logits_from_features(X, src, dst, edge, weights=bundle, deg=24)


def gnn_v3_probs(parsed, weights=None):
    """(L,20) p(AA | backbone) in ALPHABET order; rows sum to 1."""
    logits = gnn_v3_logits(parsed, weights=weights)
    e = np.exp(logits - logits.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)
