"""Phase-4 layer heads for the Protein Intelligence Lab (pure NumPy/stdlib).

Implemented:
  * L6 learned macro head -- macro_score() + assets/macro_head.json.
    Logistic ridge trained on 2,287 ClinVar variants / 39 genes, tested on
    3,011 variants / 39 held-out genes. Default model
    I_learned_no_aggregation (chem, burial, neg_logodds, special, ddg_mlp):
    gene-held-out AUROC 0.8463 [0.8217, 0.8731]. The G_learned_full model
    (adds aggregation L61/L62) is 0.8439 [0.8195, 0.8702] -- aggregation
    adds nothing, so the default drops it. NOT clinical.
  * L2 interface/pocket detection -- interface_residues().
    Detection only; the measured LigandMPNN interface-recovery numbers
    (62.6% ligand-on / 47.2% off / 58.6% shuffled, +15.3 pp) are carried
    as provenance, not recomputed here.

Unavailable (no exportable artifacts exist -- see each function):
  * L3 function head (LOAO mean rho 0.431, 13 assays) -- function_score()
  * L3 binding head (grouped-CV rho 0.478, 96 complexes) -- binding_score()
    Round 4 saved only out-of-fold predictions, never final ridge
    coefficients / standardisation, so any number produced here would be
    fabricated. Both stubs return available=False with exactly what is
    needed to export them for real.

Guard philosophy (same as protein_input.predict_ddg_checked): missing,
wrong-source, or out-of-training-range inputs return available=False with
a reason -- never a silently computed number.
"""
import json
import math
import os

import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
MACRO_HEAD_PATH = os.path.join(_HERE, "assets", "macro_head.json")
ALPHABET = "ACDEFGHIKLMNPQRSTVWY"

# Chemistry tables exactly as layers/round4/L3L6/step3_l6.py.
_KD = dict(A=1.8, R=-4.5, N=-3.5, D=-3.5, C=2.5, Q=-3.5, E=-3.5, G=-0.4,
           H=-3.2, I=4.5, L=3.8, K=-3.9, M=1.9, F=2.8, P=-1.6, S=-0.8,
           T=-0.7, W=-0.9, Y=-1.3, V=4.2)
_PBETA = dict(A=0.83, R=0.93, N=0.89, D=0.54, C=1.19, Q=1.10, E=0.37,
              G=0.75, H=0.87, I=1.60, L=1.30, K=0.74, M=1.05, F=1.38,
              P=0.55, S=0.75, T=1.19, W=1.37, Y=1.47, V=1.70)
_CHARGE = dict(D=-1.0, E=-1.0, K=1.0, R=1.0, H=0.1)
_VOLUME = dict(A=88.6, R=173.4, N=114.1, D=111.1, C=108.5, Q=143.8,
               E=138.4, G=60.1, H=153.2, I=166.7, L=166.7, K=168.6,
               M=162.9, F=189.9, P=112.7, S=89.0, T=116.1, W=227.8,
               Y=193.6, V=140.0)


def _charge(a):
    return _CHARGE.get(a, 0.0)


def chem_distance(wt, mut):
    """L6 'chem' feature: mean of normalised |dKD|, |dcharge|, |dvolume|."""
    return (abs(_KD[mut] - _KD[wt]) / 9.0
            + abs(_charge(mut) - _charge(wt)) / 2.0
            + abs(_VOLUME[mut] - _VOLUME[wt]) / 167.7) / 3.0


def _residue_agg(a):
    return 0.5 * (_KD[a] + 4.5) / 9.0 + 0.3 * (_PBETA[a] - 0.37) / 1.33 \
        - 0.2 * abs(_charge(a))


_AGG = {a: _residue_agg(a) for a in ALPHABET}


def _local_agg(seq, pos1):
    """Max mean aggregation propensity over 5-mer windows covering pos1
    (1-based), exactly step3_l6.local_agg."""
    vals = [_AGG[c] for c in seq]
    best = -9e9
    for s in range(max(0, pos1 - 5), min(pos1, len(seq) - 4)):
        best = max(best, sum(vals[s:s + 5]) / 5.0)
    return best


# --------------------------------------------------------------------------
# L6 learned macro head
# --------------------------------------------------------------------------
_MACRO_CACHE = {}


def load_macro_head(path=None):
    path = os.path.abspath(path or MACRO_HEAD_PATH)
    if path not in _MACRO_CACHE:
        with open(path) as fh:
            _MACRO_CACHE[path] = json.load(fh)
    return _MACRO_CACHE[path]


def macro_provenance(model=None, head=None):
    head = head or load_macro_head()
    model = model or head["default_model"]
    m = head["models"][model]
    return {
        "model": model,
        "evidence": "internal",
        "not_clinical": True,
        "label": head["label"],
        "training_variants": head["primary_split"]["n_train"],
        "training_genes": head["primary_split"]["n_train_genes"],
        "test_variants": head["primary_split"]["n_test"],
        "test_genes": head["primary_split"]["n_test_genes"],
        "panel_variants": head["panel"]["n_variants"],
        "panel_genes": head["panel"]["n_genes"],
        "gene_heldout_auroc": m["gene_heldout_auroc_test"],
        "auroc_ci95": m["auroc_ci95_gene_cluster_bootstrap"],
        "per_gene_auroc_median": m["per_gene_auroc_median_test"],
        "features": list(m["features"]),
        "domain": head["domain"],
        "asset": "assets/macro_head.json",
    }


def _unavailable(kind, reason, provenance, features=None):
    return {"available": False, "kind": kind, "score": None, "logit": None,
            "reason": reason, "features": features or {},
            "warnings": [], "provenance": provenance}


def macro_score(wt, mut, *, ddg_mlp=None, ddg_source=None,
                log_odds=None, log_odds_source=None,
                burial_count=None, burial=None,
                seq=None, pos_index=None,
                plddt=None, seq_length=None,
                model=None, allow_extrapolation=False, head_path=None):
    """L6 macro score for one missense mutation. Returns a dict:
    {available, score, logit, features, warnings, reason, provenance}.
    score = sigmoid(logit), a pathogenic-vs-benign ranking score on the
    ClinVar panel's scale -- NOT a clinical probability.

    Required inputs (the training features; chem/special are computed
    here from wt/mut):
      ddg_mlp        L3 stability MLP v2 ddG (kcal/mol), with
      ddg_source     exactly "stability_mlp_v2" (app:
                     ddg_pred.metadata.get("head")); ridge ddG is a
                     different feature and is rejected.
      log_odds       log[p(mut)/p(wt)], with
      log_odds_source exactly "proteinmpnn" (app: P["probs_source"]);
                     own-GNN log-odds are out-of-distribution.
      burial_count   CA neighbours <10A excluding |i-j|<=1
                     (app: int(P["neigh"][selected])), OR
      burial         the pre-scaled feature min(count/25, 1).
    G_learned_full additionally needs seq + pos_index (0-based) for the
    aggregation features L61/L62. Optional plddt / seq_length, when given,
    are checked against the training domain (pLDDT>=50, length 50-1000).
    Any feature outside its observed training range is unavailable unless
    allow_extrapolation=True (then it is scored and flagged in warnings).
    """
    head = load_macro_head(head_path)
    model = model or head["default_model"]
    if model not in head["models"]:
        raise ValueError(f"unknown macro model {model!r}; "
                         f"choose from {sorted(head['models'])}")
    m = head["models"][model]
    prov = macro_provenance(model, head)
    wt, mut = (wt or "").upper(), (mut or "").upper()
    if wt not in ALPHABET or mut not in ALPHABET:
        return _unavailable(
            "macro_score",
            f"Macro head only covers the 20 standard amino acids; "
            f"got {wt}->{mut}.", prov)
    if wt == mut:
        return _unavailable(
            "macro_score",
            "Macro head was trained on missense variants (wt != mut); "
            "a synonymous change has no training analogue.", prov)
    if ddg_mlp is None or not np.isfinite(ddg_mlp):
        return _unavailable(
            "macro_score",
            "Macro score unavailable: ddg_mlp (L3 stability MLP v2 ddG) "
            "is missing. It is the head's strongest feature; imputing it "
            "would fabricate the score.", prov)
    if ddg_source != "stability_mlp_v2":
        return _unavailable(
            "macro_score",
            f"Macro score unavailable: ddG source is {ddg_source!r}, but "
            "the head was trained on stability MLP v2 ddG specifically "
            "(ridge ddG / assumed values are a different feature scale). "
            "Pass ddg_source='stability_mlp_v2' only for MLP v2 values "
            "(app: ddg_pred.metadata.get('head')).", prov)
    if log_odds is None or not np.isfinite(log_odds):
        return _unavailable(
            "macro_score",
            "Macro score unavailable: ProteinMPNN log-odds missing.", prov)
    if log_odds_source != "proteinmpnn":
        return _unavailable(
            "macro_score",
            f"Macro score unavailable: log-odds source is "
            f"{log_odds_source!r}, but the head was trained on ProteinMPNN "
            "v_48_020 unconditional log-odds. Own-GNN log-odds are not "
            "calibrated to that scale, so scoring here would be "
            "out-of-distribution.", prov)
    if burial_count is not None:
        if not np.isfinite(burial_count) or burial_count < 0:
            return _unavailable("macro_score",
                                f"Invalid burial_count {burial_count!r}.",
                                prov)
        burial_feat = min(float(burial_count) / 25.0, 1.0)
    elif burial is not None and np.isfinite(burial):
        burial_feat = float(burial)
    else:
        return _unavailable(
            "macro_score",
            "Macro score unavailable: burial missing (pass burial_count = "
            "CA neighbours <10A, or burial = min(count/25, 1)).", prov)
    if plddt is not None and plddt < 50:
        return _unavailable(
            "macro_score",
            f"Macro score unavailable: pLDDT {plddt:.0f} < 50 at this "
            "position; training variants were filtered to pLDDT>=50, so "
            "the structure (and every structure-derived feature) is "
            "outside the training domain.", prov)
    length = seq_length if seq_length is not None else \
        (len(seq) if seq else None)
    if length is not None and not (50 <= length <= 1000):
        return _unavailable(
            "macro_score",
            f"Macro score unavailable: sequence length {length} outside "
            "the training domain (50-1000 residues).", prov)

    feats = {
        "chem": chem_distance(wt, mut),
        "burial": burial_feat,
        "neg_logodds": -float(log_odds),
        "special": 1.0 if (wt in "CGP" or mut in "CGP") else 0.0,
        "ddg_mlp": float(ddg_mlp),
    }
    if "L61" in m["features"] or "L62" in m["features"]:
        if not seq or pos_index is None or not (0 <= pos_index < len(seq)) \
                or seq[pos_index] != wt \
                or any(c not in ALPHABET for c in seq):
            return _unavailable(
                "macro_score",
                f"Model {model} needs seq + pos_index (0-based, "
                "seq[pos_index] == wt, standard AAs only) for aggregation "
                "features L61/L62; use the default no-aggregation model "
                "if sequence context is unavailable.", prov, feats)
        pos1 = pos_index + 1
        mutseq = seq[:pos_index] + mut + seq[pos_index + 1:]
        agg_wt = _local_agg(seq, pos1)
        agg_mut = _local_agg(mutseq, pos1)
        exp_wt = 1.0 - burial_feat
        exp_mut = min(max((1.0 - burial_feat) + feats["chem"] * burial_feat,
                          0.0), 1.0)
        feats["L61"] = agg_mut - agg_wt
        feats["L62"] = agg_mut * exp_mut - agg_wt * exp_wt

    warnings = []
    ood = []
    for name, lo, hi in zip(m["features"], m["train_feature_min"],
                            m["train_feature_max"]):
        if not (lo <= feats[name] <= hi):
            ood.append(f"{name}={feats[name]:.4g} outside training range "
                       f"[{lo:.4g}, {hi:.4g}]")
    if ood and not allow_extrapolation:
        return _unavailable(
            "macro_score",
            "Macro score unavailable: out-of-distribution input(s) -- "
            + "; ".join(ood)
            + ". The logistic head was never trained there; extrapolating "
              "would present an unvalidated number as a measurement.",
            prov, feats)
    if ood:
        warnings.append("Extrapolated outside training range: "
                        + "; ".join(ood))

    x = np.array([feats[name] for name in m["features"]], dtype=float)
    xs = (x - np.array(m["feature_mean"])) / np.array(m["feature_sd"])
    logit = float(xs @ np.array(m["weights_std"]) + m["intercept"])
    score = 1.0 / (1.0 + math.exp(-max(min(logit, 30.0), -30.0)))
    return {"available": True, "kind": "macro_score", "score": score,
            "logit": logit, "reason": None, "features": feats,
            "warnings": warnings, "provenance": prov}


# --------------------------------------------------------------------------
# L3 function / binding heads: measured, but no exportable artifacts
# --------------------------------------------------------------------------
FUNCTION_PROVENANCE = {
    "model": "Round 4 L3 function ridge (chem+burial+MLP-ddG)",
    "evidence": "internal",
    "available": False,
    "metric": "leave-one-assay-out mean per-assay Spearman rho",
    "rho": 0.431,
    "n_assays": 13,
    "n_singles": 50959,
    "feature_set": "feats18[1:14] chemistry/BLOSUM + feats18[14:17] burial "
                   "terms + ddg_mlp (17 features; log-odds excluded)",
    "source": "layers/round4/L3L6/results/step2_function_binding.json, "
              "function_loao_predictions.csv",
}

BINDING_PROVENANCE = {
    "model": "Round 4 L3 binding ridge + interface (all_plus_interface)",
    "evidence": "internal",
    "available": False,
    "metric": "grouped protein-pair CV pooled Spearman rho (OOF)",
    "rho": 0.478,
    "rho_chem_burial_iface_plus_mlp_ddg": 0.480,
    "n_complexes": 96,
    "n_mutations": 3550,
    "interface_required": True,
    "interface_features": "iface4 = [partner-CA contacts <10A, min partner "
                          "CA distance capped at 20A, contacts*|d_hydro_KD|, "
                          "contacts*d_hydro_KD]; without a partner chain "
                          "these are undefined (rho collapses to 0.237 "
                          "for all_18_no_interface)",
    "source": "layers/round4/L3L6/results/step2_function_binding.json, "
              "binding_oof_predictions.csv",
}


def function_score(wt=None, mut=None, **_kwargs):
    """UNAVAILABLE: no final function-head coefficients were ever saved.

    Round 4 (step2_function_binding.py:function_loao) fit a fresh ridge
    (lam=10) per held-out assay and saved only LOAO predictions
    (function_loao_predictions.csv: assay, mutant, y, predictions -- no
    features, no coefficients, no mu/sd/ym). Coefficients cannot be
    recovered from predictions alone. To export for real, someone must:
      1. rebuild the 17-feature rows for all 13 assays (ProteinGym DMS +
         structures + ProteinMPNN cache; step2 build_assay, ~20 min CPU
         in Round 4, mostly feature building -- not a large retrain),
      2. fit ONE final ridge on all assays (or state a per-assay choice),
      3. save coefficients + feature mu/sd + y-mean + feature order,
      4. label the output a ranking score: DMS scales are assay-specific,
         so the LOAO rho=0.431 does not make it a universal 'function'
         number, and the final all-assay fit itself is unevaluated
         (rho estimates the procedure, not that exact coefficient set).
    Until then this returns available=False; do not substitute -ddG or
    log-odds and call it the function head (their LOAO rhos are 0.386 /
    0.289, different quantities)."""
    return _unavailable(
        "function_score",
        "Function head unavailable: Round 4 measured it (LOAO rho=0.431, "
        "13 assays) but saved no exportable coefficients -- only "
        "out-of-fold predictions. Exporting needs a final ridge fit on "
        "rebuilt assay features plus saved mu/sd/y-mean (see docstring).",
        dict(FUNCTION_PROVENANCE))


def binding_score(wt=None, mut=None, *, interface_contacts=None,
                  interface_mindist=None, **_kwargs):
    """UNAVAILABLE: no final binding-head coefficients were ever saved,
    and interface features are mandatory.

    Round 4 (step2_function_binding.py:binding_cv) fit ridges inside
    grouped CV folds and saved only OOF predictions
    (binding_oof_predictions.csv -- no features/coefficients/mu/sd).
    The rho=0.478 head is all_18 + iface4; dropping the interface drops
    rho to 0.237, so a monomer-only 'binding score' would be a different,
    much weaker model wearing the 0.478 label. To export for real:
      1. rebuild SKEMPI >=10 rows (3,550 mutations / 96 complexes) with
         feats18 + ddg_mlp + iface4 from partner-chain CA coords
         (step2 build_binding; partner chain required per mutation),
      2. fit ONE final ridge (lam=10) on all rows, save coefficients +
         mu/sd/y-mean + feature order,
      3. at inference require partner-chain coordinates; if the loaded
         structure has no partner/interface, return unavailable.
    Until then this returns available=False (with a stronger reason when
    interface inputs are also missing)."""
    if interface_contacts is None or interface_mindist is None:
        reason = ("Binding head unavailable: it requires interface "
                  "features from a partner chain (contacts <10A and min "
                  "distance), which were not supplied -- and no final "
                  "coefficients were saved in Round 4 either (only OOF "
                  "predictions, rho=0.478). A monomer-only substitute "
                  "would not be this model (no-interface rho=0.237).")
    else:
        reason = ("Binding head unavailable: Round 4 measured it "
                  "(grouped-CV rho=0.478, 96 complexes) but saved no "
                  "exportable coefficients -- only out-of-fold "
                  "predictions. Exporting needs a final ridge fit on "
                  "rebuilt SKEMPI features plus saved mu/sd/y-mean "
                  "(see docstring).")
    return _unavailable("binding_score", reason, dict(BINDING_PROVENANCE))


# --------------------------------------------------------------------------
# L2 interface / pocket detection
# --------------------------------------------------------------------------
INTERFACE_PROVENANCE = {
    "evidence": "internal",
    "measurement": "Round 4 L2: 200 PDB protein-ligand complexes, "
                   "48,907 residues, 2,123 interface residues, 141 ligands",
    "interface_recovery_ligand_on": 0.626,
    "interface_recovery_ligand_off": 0.472,
    "interface_recovery_shuffled_ligand": 0.586,
    "paired_gain_pp": 15.3,
    "paired_gain_ci95_pp": [13.2, 17.5],
    "note": "Recovery numbers are LigandMPNN (ligandmpnn_v_32_020_25) "
            "design recovery at the interface, not own-GNN accuracy and "
            "not a property of this detector. Detection here only "
            "reproduces the interface definition.",
    "source": "layers/round4/L2_binding/L2_MEGA.md",
}


def _ligand_atom_array(ligand_atoms):
    """Accept an (M,3) array or app-style ligand dicts [{'atoms':...}]."""
    if ligand_atoms is None:
        return np.zeros((0, 3))
    if isinstance(ligand_atoms, (list, tuple)) and ligand_atoms and \
            isinstance(ligand_atoms[0], dict):
        parts = [np.asarray(g["atoms"], dtype=float)
                 for g in ligand_atoms if len(g.get("atoms", []))]
        return np.vstack(parts) if parts else np.zeros((0, 3))
    arr = np.asarray(ligand_atoms, dtype=float)
    if arr.size == 0:
        return np.zeros((0, 3))
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"ligand_atoms must be (M,3), got {arr.shape}")
    return arr


def interface_residues(ca_coords=None, ligand_atoms=None, cutoff=5.0,
                       atoms=None, atom_res=None, mode="ca"):
    """Residue indices at a ligand interface. Returns a dict:
    {available, indices, n_interface, cutoff, mode, definition, reason,
     provenance}.

    mode="ca" (default, the Round-4 L2 definition): residue CA within
      <=cutoff A of any ligand atom. (L2 used strict <5A; <= is used here
      per Phase-4 spec -- the difference is measure-zero on real coords.)
    mode="any_atom" (the app pocket-view definition): any atom of the
      residue within <=cutoff A; needs atoms (N,3) + atom_res (N,).
    ligand_atoms: (M,3) array or app P["ligands"] dicts with "atoms".
    No ligand atoms -> available=False, indices=[]: 'no ligand loaded'
    must not be read as 'interface is empty'.
    """
    prov = dict(INTERFACE_PROVENANCE)
    lig = _ligand_atom_array(ligand_atoms)
    base = {"indices": [], "n_interface": 0, "cutoff": float(cutoff),
            "mode": mode, "provenance": prov}
    if len(lig) == 0:
        return dict(base, available=False,
                    definition=None,
                    reason="No ligand atoms supplied (e.g. AlphaFold model "
                           "or ligand-free upload); interface is unknown, "
                           "not empty.")
    if mode == "ca":
        if ca_coords is None:
            raise ValueError("mode='ca' needs ca_coords (L,3)")
        ca = np.asarray(ca_coords, dtype=float)
        if ca.ndim != 2 or ca.shape[1] != 3:
            raise ValueError(f"ca_coords must be (L,3), got {ca.shape}")
        idx = []
        for s in range(0, len(ca), 2000):
            d = np.linalg.norm(ca[s:s + 2000, None] - lig[None], axis=2)
            idx.extend((s + np.where((d <= cutoff).any(1))[0]).tolist())
        definition = (f"CA within <={cutoff:g} A of any ligand atom "
                      "(Round-4 L2 interface definition)")
    elif mode == "any_atom":
        if atoms is None or atom_res is None:
            raise ValueError("mode='any_atom' needs atoms (N,3) and "
                             "atom_res (N,)")
        atoms = np.asarray(atoms, dtype=float)
        atom_res = np.asarray(atom_res).astype(int)
        if atoms.ndim != 2 or atoms.shape[1] != 3 \
                or len(atom_res) != len(atoms):
            raise ValueError("atoms must be (N,3) with atom_res (N,)")
        found = set()
        for s in range(0, len(atoms), 2000):
            d = np.linalg.norm(atoms[s:s + 2000, None] - lig[None], axis=2)
            found.update(int(atom_res[s + k])
                         for k in np.where((d <= cutoff).any(1))[0])
        idx = sorted(found)
        definition = (f"any atom within <={cutoff:g} A of any ligand atom "
                      "(app pocket-view definition; superset of the L2 "
                      "CA definition)")
    else:
        raise ValueError(f"unknown mode {mode!r}; use 'ca' or 'any_atom'")
    return dict(base, available=True, indices=[int(i) for i in idx],
                n_interface=len(idx), definition=definition, reason=None)
