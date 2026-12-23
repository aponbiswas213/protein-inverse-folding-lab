"""Phase-4 layer exports: scaled GNN v2 (NumPy), L6 macro head,
L3 function/binding unavailability, L2 interface detection.
Run: cd streamlit_app && ../.venv/bin/python -m unittest tests.test_layer_heads
"""
import json
import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import gnn_v2_inference as gnn2
import gnn_v3_inference as gnn3
import gnn_v4_inference as gnn4
import layer_heads as lh

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def helix_backbone(n=40):
    """Synthetic alpha-helix-like backbone (L,4,3) N,CA,C,O."""
    t = np.arange(n)
    ca = np.stack([2.3 * np.cos(np.deg2rad(100) * t),
                   2.3 * np.sin(np.deg2rad(100) * t), 1.5 * t], axis=1)
    backbone = np.stack([ca + [-1.2, 0.3, -0.4], ca,
                         ca + [1.1, -0.4, 0.5], ca + [1.6, -1.2, 0.9]],
                        axis=1)
    return backbone


class TestGnnV2(unittest.TestCase):
    def test_asset_shapes_and_provenance(self):
        bundle = gnn2.load_weights()
        self.assertEqual(bundle["hidden"], 80)
        self.assertEqual(bundle["layers"], 3)
        self.assertEqual(bundle["upd_prefix"], "upd")
        self.assertEqual(bundle["provenance"]["test_top1"], 0.1881)
        self.assertEqual(bundle["provenance"]["training_proteins"], 3223)
        w = bundle["weights"]
        self.assertEqual(w["encoder.0.weight"].shape, (80, 25))
        self.assertEqual(w["msg_e.2.weight"].shape, (80, 27))
        self.assertEqual(w["head.3.weight"].shape, (20, 80))
        self.assertEqual(w["mu"].shape, (25,))

    def test_probs_shape_rowsum_deterministic(self):
        backbone = helix_backbone(40)
        p1 = gnn2.gnn_v2_probs(backbone)
        p2 = gnn2.gnn_v2_probs({"backbone": backbone, "ca": backbone[:, 1]})
        self.assertEqual(p1.shape, (40, 20))
        np.testing.assert_allclose(p1.sum(1), 1.0, atol=1e-6)
        self.assertTrue((p1 > 0).all())
        np.testing.assert_array_equal(p1, p2)

    def test_small_protein_and_errors(self):
        p = gnn2.gnn_v2_probs(helix_backbone(6))  # L<k, L<9 padding path
        self.assertEqual(p.shape, (6, 20))
        np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-6)
        with self.assertRaises(ValueError):
            gnn2.gnn_v2_probs({"backbone": None, "ca": np.zeros((10, 3))})
        with self.assertRaises(ValueError):
            gnn2.gnn_v2_probs(np.zeros((1, 4, 3)))

    def test_features_and_graph_shapes(self):
        backbone = helix_backbone(40)
        X, neigh = gnn2.features25(backbone[:, 1])
        self.assertEqual(X.shape, (40, 25))
        self.assertEqual(neigh.shape, (40,))
        src, dst, edge, kk = gnn2.build_graph(backbone, k=24)
        self.assertEqual(kk, 24)
        self.assertEqual(edge.shape, (40 * 24, 27))
        self.assertEqual(len(src), len(dst))

    def test_v1_asset_loads_through_same_forward(self):
        v1 = os.path.join(HERE, "assets", "gnn_weights.npz")
        bundle = gnn2.load_weights(v1)
        self.assertEqual((bundle["hidden"], bundle["layers"]), (48, 2))
        p = gnn2.gnn_v2_probs(helix_backbone(30), weights=v1)
        self.assertEqual(p.shape, (30, 20))
        np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-6)


class TestGnnV3(unittest.TestCase):
    def test_asset_shapes_and_provenance(self):
        bundle = gnn2.load_weights(gnn3.DEFAULT_WEIGHTS)
        self.assertEqual(bundle["hidden"], 128)
        self.assertEqual(bundle["layers"], 4)
        self.assertEqual(bundle["provenance"]["test_top1"], 0.2379)
        self.assertEqual(bundle["provenance"]["test_top5"], 0.6047)
        self.assertEqual(bundle["provenance"]["probs_source"], "own_gnn")
        self.assertEqual(gnn3.PROVENANCE["test_top1"], 0.2379)
        w = bundle["weights"]
        self.assertEqual(w["encoder.0.weight"].shape, (128, 33))
        self.assertEqual(w["msg_e.3.weight"].shape, (128, 65))
        self.assertEqual(w["head.3.weight"].shape, (20, 128))
        self.assertEqual(w["mu"].shape, (33,))

    def test_probs_shape_rowsum_deterministic(self):
        backbone = helix_backbone(40)
        p1 = gnn3.gnn_v3_probs(backbone)
        p2 = gnn3.gnn_v3_probs({"backbone": backbone,
                                "ca": backbone[:, 1]})
        self.assertEqual(p1.shape, (40, 20))
        np.testing.assert_allclose(p1.sum(1), 1.0, atol=1e-6)
        self.assertTrue((p1 > 0).all())
        np.testing.assert_array_equal(p1, p2)

    def test_small_protein_and_features(self):
        p = gnn3.gnn_v3_probs(helix_backbone(6))
        self.assertEqual(p.shape, (6, 20))
        np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-6)
        backbone = helix_backbone(40)
        X, neigh = gnn3.features33(backbone, backbone[:, 1])
        self.assertEqual(X.shape, (40, 33))
        src, dst, edge, kk = gnn3.build_graph65(backbone, k=24)
        self.assertEqual(kk, 24)
        self.assertEqual(edge.shape, (40 * 24, 65))


class TestGnnV4(unittest.TestCase):
    def test_provenance_and_asset(self):
        self.assertEqual(gnn4.PROVENANCE["test_top1"], 0.2860)
        self.assertEqual(gnn4.PROVENANCE["test_top5"], 0.6745)
        self.assertEqual(gnn4.PROVENANCE["probs_source"], "own_gnn")
        w = gnn4._decoder_weights()
        self.assertEqual(w["a_aa_emb.weight"].shape, (20, 128))
        self.assertEqual(w["b_mlp.0.weight"].shape, (256, 311))
        self.assertEqual(w["b_mlp.6.weight"].shape, (20, 256))

    def test_probs_shape_rowsum_deterministic(self):
        backbone = helix_backbone(40)
        p1 = gnn4.gnn_v4_probs(backbone)
        p2 = gnn4.gnn_v4_probs({"backbone": backbone,
                                "ca": backbone[:, 1]})
        self.assertEqual(p1.shape, (40, 20))
        np.testing.assert_allclose(p1.sum(1), 1.0, atol=1e-5)
        self.assertTrue((p1 > 0).all())
        np.testing.assert_array_equal(p1, p2)

    def test_small_protein(self):
        p = gnn4.gnn_v4_probs(helix_backbone(6))
        self.assertEqual(p.shape, (6, 20))
        np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-5)


class TestMacroHead(unittest.TestCase):
    KW = dict(ddg_mlp=1.5, ddg_source="stability_mlp_v2",
              log_odds=-3.0, log_odds_source="proteinmpnn",
              burial_count=20)

    def test_score_matches_manual_logistic(self):
        out = lh.macro_score("R", "H", **self.KW)
        self.assertTrue(out["available"], out["reason"])
        head = lh.load_macro_head()
        m = head["models"][head["default_model"]]
        feats = out["features"]
        self.assertAlmostEqual(feats["burial"], 0.8)
        self.assertAlmostEqual(feats["neg_logodds"], 3.0)
        self.assertAlmostEqual(feats["chem"], lh.chem_distance("R", "H"))
        x = np.array([feats[f] for f in m["features"]])
        logit = float(((x - m["feature_mean"]) / m["feature_sd"])
                      @ np.array(m["weights_std"]) + m["intercept"])
        self.assertAlmostEqual(out["logit"], logit, places=10)
        self.assertAlmostEqual(out["score"],
                               1 / (1 + math.exp(-logit)), places=10)
        prov = out["provenance"]
        self.assertTrue(prov["not_clinical"])
        self.assertEqual(prov["training_genes"], 39)
        self.assertEqual(prov["test_genes"], 39)
        self.assertAlmostEqual(prov["gene_heldout_auroc"], 0.8463, places=3)

    def test_burial_fraction_equivalent(self):
        a = lh.macro_score("A", "V", **self.KW)
        kw = dict(self.KW, burial_count=None, burial=0.8)
        b = lh.macro_score("A", "V", **kw)
        self.assertTrue(a["available"] and b["available"])
        self.assertAlmostEqual(a["score"], b["score"], places=12)

    def test_missing_and_wrong_source_unavailable(self):
        cases = [
            dict(self.KW, ddg_mlp=None),
            dict(self.KW, ddg_source=None),
            dict(self.KW, ddg_source="ridge18"),
            dict(self.KW, log_odds=None),
            dict(self.KW, log_odds_source="own_gnn"),
            dict(self.KW, log_odds_source=None),
            dict(self.KW, burial_count=None, burial=None),
        ]
        for kw in cases:
            out = lh.macro_score("R", "H", **kw)
            self.assertFalse(out["available"], kw)
            self.assertIsNone(out["score"])
            self.assertTrue(out["reason"])

    def test_ood_and_domain_unavailable(self):
        out = lh.macro_score("R", "H", **dict(self.KW, ddg_mlp=9.0))
        self.assertFalse(out["available"])
        self.assertIn("out-of-distribution", out["reason"])
        out = lh.macro_score("R", "H", allow_extrapolation=True,
                             **dict(self.KW, ddg_mlp=9.0))
        self.assertTrue(out["available"])
        self.assertTrue(out["warnings"])
        self.assertFalse(lh.macro_score("R", "H", plddt=30,
                                        **self.KW)["available"])
        self.assertFalse(lh.macro_score("R", "H", seq_length=20,
                                        **self.KW)["available"])
        self.assertFalse(lh.macro_score("R", "R", **self.KW)["available"])
        self.assertFalse(lh.macro_score("X", "H", **self.KW)["available"])

    def test_full_model_needs_sequence(self):
        out = lh.macro_score("R", "H", model="G_learned_full", **self.KW)
        self.assertFalse(out["available"])
        seq = "ACDEFGHIKLMNPQRSTVWY" * 3
        seq = seq[:30] + "R" + seq[31:]
        out = lh.macro_score("R", "H", model="G_learned_full",
                             seq=seq, pos_index=30, **self.KW)
        self.assertTrue(out["available"], out["reason"])
        self.assertIn("L61", out["features"])
        self.assertAlmostEqual(out["provenance"]["gene_heldout_auroc"],
                               0.8439, places=3)

    def test_macro_asset_contents(self):
        with open(os.path.join(HERE, "assets", "macro_head.json")) as fh:
            head = json.load(fh)
        self.assertTrue(head["not_clinical"])
        self.assertEqual(head["default_model"], "I_learned_no_aggregation")
        for m in head["models"].values():
            n = len(m["features"])
            for key in ("weights_std", "feature_mean", "feature_sd",
                        "train_feature_min", "train_feature_max"):
                self.assertEqual(len(m[key]), n)


class TestFunctionBindingUnavailable(unittest.TestCase):
    def test_function_unavailable_with_provenance(self):
        out = lh.function_score("A", "V", ddg_mlp=1.0)
        self.assertFalse(out["available"])
        self.assertIsNone(out["score"])
        self.assertAlmostEqual(out["provenance"]["rho"], 0.431, places=3)
        self.assertEqual(out["provenance"]["n_assays"], 13)

    def test_binding_requires_interface_and_still_unavailable(self):
        out = lh.binding_score("A", "V")
        self.assertFalse(out["available"])
        self.assertIn("interface", out["reason"])
        self.assertTrue(out["provenance"]["interface_required"])
        out = lh.binding_score("A", "V", interface_contacts=12,
                               interface_mindist=4.0)
        self.assertFalse(out["available"])
        self.assertAlmostEqual(out["provenance"]["rho"], 0.478, places=3)
        self.assertEqual(out["provenance"]["n_complexes"], 96)


class TestInterfaceResidues(unittest.TestCase):
    def setUp(self):
        self.ca = np.array([[0.0, 0, 0], [3.0, 0, 0], [10.0, 0, 0],
                            [20.0, 0, 0]])
        self.lig = np.array([[1.0, 0, 0], [8.0, 0, 0]])

    def test_ca_mode_le_cutoff(self):
        out = lh.interface_residues(self.ca, self.lig, cutoff=5.0)
        self.assertTrue(out["available"])
        # CA0 d=1, CA1 d=2, CA2 d=2 (to lig atom 2), CA3 far
        self.assertEqual(out["indices"], [0, 1, 2])
        self.assertEqual(out["n_interface"], 3)
        self.assertAlmostEqual(
            out["provenance"]["interface_recovery_ligand_on"], 0.626)
        self.assertAlmostEqual(out["provenance"]["paired_gain_pp"], 15.3)
        # exactly at cutoff counts (<= definition)
        out = lh.interface_residues(np.array([[5.0, 0, 0]]),
                                    np.array([[0.0, 0, 0]]), cutoff=5.0)
        self.assertEqual(out["indices"], [0])

    def test_any_atom_mode_and_ligand_dicts(self):
        atoms = np.array([[0.0, 0, 0], [30.0, 0, 0], [4.5, 0, 0]])
        atom_res = np.array([0, 1, 1])  # residue 1 has one near atom
        out = lh.interface_residues(
            ligand_atoms=[{"atoms": [[0.0, 0, 0]]}], atoms=atoms,
            atom_res=atom_res, mode="any_atom")
        self.assertTrue(out["available"])
        self.assertEqual(out["indices"], [0, 1])

    def test_no_ligand_is_unknown_not_empty(self):
        for lig in (None, [], np.zeros((0, 3))):
            out = lh.interface_residues(self.ca, lig)
            self.assertFalse(out["available"])
            self.assertEqual(out["indices"], [])
            self.assertIn("unknown", out["reason"])


if __name__ == "__main__":
    unittest.main()
