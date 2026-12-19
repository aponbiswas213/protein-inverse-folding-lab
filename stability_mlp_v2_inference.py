"""Pure-NumPy inference for L3 stability head v2 (MLP ensemble, 98 features).
No torch/sklearn needed. Files beside this module:
  stability_mlp_v2.npz  (weights + feature_mean/sd)
  stability_mlp_v2.json (feature order/definitions, chemistry tables, metrics)

Usage:
  from stability_mlp_v2_inference import predict_ddg, build_rich_features
  # seq: chain sequence (str); cas: (L,3) CA coords in Angstrom, same order;
  # log_p: (L,20) ProteinMPNN v_48_020 unconditional log-probs, columns in
  #        alphabet order ACDEFGHIKLMNPQRSTVWY, chain backbone alone.
  ddg = predict_ddg(seq, cas, log_p, pos1=74, wt='I', mut='T')  # kcal/mol, <0 stabilising
Or score prebuilt 98-feature vectors: predict_ddg_from_features(X).
"""
import json, math, os
import numpy as np

_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "assets")
_META = json.load(open(os.path.join(_DIR, "stability_mlp_v2.json")))
_W = np.load(os.path.join(_DIR, "stability_mlp_v2.npz"))
ALPH = _META["alphabet"]; AAI = {a: i for i, a in enumerate(ALPH)}
KD = _META["chemistry_tables"]["kyte_doolittle"]
VOL = _META["chemistry_tables"]["zamyatnin_volume_A3"]
CHARGE = _META["chemistry_tables"]["charge_pH7"]
BLOSUM = np.array(_META["chemistry_tables"]["blosum62_rows_in_alphabet_order"])
FEATURE_ORDER = _META["feature_order"]
_erf = np.vectorize(math.erf)

def _gelu(z):
    return 0.5 * z * (1.0 + _erf(z / math.sqrt(2.0)))

def predict_ddg_from_features(X):
    """X: (98,) or (n,98) rich features in FEATURE_ORDER -> ddG kcal/mol array."""
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[None, :]
    assert X.shape[1] == 98, X.shape
    Xs = (X - _W["feature_mean"]) / _W["feature_sd"]
    preds = []
    for s in range(_W["W1"].shape[0]):
        h = _gelu(Xs @ _W["W1"][s].T + _W["b1"][s])
        h = _gelu(h @ _W["W2"][s].T + _W["b2"][s])
        preds.append((h @ _W["W3"][s].T + _W["b3"][s]).ravel())
    return np.mean(preds, axis=0)

def _chem(wt, mut):
    dc = CHARGE[mut] - CHARGE[wt]; dh = KD[mut] - KD[wt]
    dv = (VOL[mut] - VOL[wt]) / 100.0; arom = set("FWY")
    return [dc, abs(dc), dh, abs(dh), dv, abs(dv),
            float(BLOSUM[AAI[wt], AAI[mut]]),
            1.0 if mut == "P" and wt != "P" else 0.0,
            1.0 if wt == "P" and mut != "P" else 0.0,
            1.0 if mut == "G" and wt != "G" else 0.0,
            1.0 if wt == "G" and mut != "G" else 0.0,
            1.0 if (wt == "C") != (mut == "C") else 0.0,
            1.0 if (wt in arom) != (mut in arom) else 0.0]

def build_rich_features(seq, cas, log_p, pos1, wt, mut):
    """98 features for wt->mut at 1-based pos1. seq[pos1-1] must equal wt.
    cas: (L,3) CA coords; log_p: (L,20) MPNN unconditional log-probs."""
    i = pos1 - 1; L = len(seq)
    assert seq[i] == wt, (pos1, seq[i], wt)
    c = np.asarray(cas, float); log_p = np.asarray(log_p, float)
    assert c.shape == (L, 3) and log_p.shape == (L, 20)
    d = np.sqrt(((c - c[i]) ** 2).sum(1))
    idx = np.arange(L); far = np.abs(idx - i) > 1
    burial = float((far & (d < 10.0)).sum())
    burial8 = float((far & (d < 8.0)).sum()); burial12 = float((far & (d < 12.0)).sum())
    nb = far & (d < 10.0)
    kd = np.array([KD[a] for a in seq]); vol = np.array([VOL[a] for a in seq]) / 100.
    chg = np.array([abs(CHARGE[a]) for a in seq])
    hyd = np.array([1.0 if a in "AILMFVWY" else 0.0 for a in seq])
    def wmean(v): return float(v[nb].mean()) if nb.sum() else 0.0
    cen = c.mean(0); rg = np.sqrt(((c - cen) ** 2).sum(1).mean()) + 1e-9
    p = np.exp(log_p[i]); p = p / p.sum()
    ent = float(-(p * np.log(p + 1e-12)).sum())
    rank = np.empty(20, int); rank[np.argsort(-p)] = np.arange(20)
    lo = float(log_p[i, AAI[mut]] - log_p[i, AAI[wt]])
    chem = _chem(wt, mut)
    dc, adc, dh, adh, dv, adv, blosum = chem[:7]
    nb_kd = wmean(kd)
    vals = [lo, float(log_p[i, AAI[wt]]), float(log_p[i, AAI[mut]]),
            float(p[AAI[wt]]), float(p[AAI[mut]]),
            float(rank[AAI[wt]]), float(rank[AAI[mut]]), ent, float(p.max()), abs(lo)]
    vals += chem
    vals += [KD[wt], KD[mut], VOL[wt] / 100., VOL[mut] / 100.,
             CHARGE[wt], CHARGE[mut], abs(CHARGE[mut])]
    vals += [1.0 if wt == a else 0.0 for a in ALPH]
    vals += [1.0 if mut == a else 0.0 for a in ALPH]
    vals += [burial, burial8, burial12, nb_kd, wmean(chg), wmean(hyd), wmean(vol),
             float(np.sqrt(((c[i] - cen) ** 2).sum()) / rg),
             float(kd[max(0, i - 2):i + 3].mean()), float(kd[max(0, i - 5):i + 6].mean()),
             i / max(L - 1, 1), min(i, L - 1 - i) / max(L, 1)]
    vals += [burial * dh, burial * adc, burial * lo, burial * dc, burial * adv,
             burial * blosum, burial * KD[mut], burial * abs(CHARGE[mut]),
             burial * chem[7], burial * chem[9], burial * burial / 100.,
             lo * dh, lo * adc,
             min(lo, 8.) ** 2 / 10. if lo > 0 else -(min(-lo, 8.) ** 2) / 10.,
             ent * lo, nb_kd * dh]
    assert len(vals) == 98, len(vals)
    return np.array(vals, float)

def predict_ddg(seq, cas, log_p, pos1, wt, mut):
    """Predicted ddG kcal/mol (<0 stabilising) for one mutation."""
    return float(predict_ddg_from_features(
        build_rich_features(seq, cas, log_p, pos1, wt, mut))[0])
