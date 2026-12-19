"""Tests for design_engine (Phase 5 masked-refinement sampler).

Run: python3 -m unittest tests.test_design_engine  (from streamlit_app/)
 or: python3 streamlit_app/tests/test_design_engine.py
No network, no app import: synthetic probs + a synthetic helix CA trace.
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import design_engine as de

WT = "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSRWWC"


def synthetic_probs(wt=WT, seed=7, wt_mass=0.45):
    rng = np.random.default_rng(seed)
    p = rng.random((len(wt), 20)) ** 3
    for i, a in enumerate(wt):
        p[i, de.AA_INDEX[a]] += wt_mass * p[i].sum()
    return p / p.sum(axis=1, keepdims=True)


def helix_ca(n):
    i = np.arange(n)
    return np.column_stack([6.0 * np.cos(np.radians(100 * i)),
                            6.0 * np.sin(np.radians(100 * i)), 1.5 * i])


class TestDesignEngine(unittest.TestCase):
    def setUp(self):
        self.probs = synthetic_probs()
        self.ca = helix_ca(len(WT))
        self.graph = de.neighbour_graph(ca=self.ca)

    def test_fixed_positions_exact(self):
        fixed = [0, 5, 17, 40, len(WT) - 1]
        designs = de.sample_masked_refinement(
            self.probs, WT, n_designs=12, temperature=1.5, rounds=6,
            fixed=fixed, seed=3, ca=self.ca)
        for d in designs:
            self.assertEqual(len(d), len(WT))
            for i in fixed:
                self.assertEqual(d[i], WT[i])

    def test_seed_reproducibility(self):
        kw = dict(n_designs=8, temperature=0.8, rounds=4, seed=123,
                  ca=self.ca, diversity_weight=1.0)
        a = de.sample_masked_refinement(self.probs, WT, **kw)
        b = de.sample_masked_refinement(self.probs, WT, **kw)
        c = de.sample_masked_refinement(self.probs, WT, **{**kw, "seed": 124})
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_omit_global_and_per_position(self):
        designs = de.sample_masked_refinement(
            self.probs, WT, n_designs=10, temperature=2.0, rounds=5,
            seed=5, ca=self.ca, omit_global="CMW",
            omit_per_position={3: "ACDEFGHIKLMNPQRSTVW", 10: "A"})
        for d in designs:
            self.assertTrue(set(d).isdisjoint(set("CMW")), d)
            self.assertEqual(d[3], "Y")          # only Y left allowed
            self.assertNotEqual(d[10], "A")

    def test_omit_everything_raises(self):
        with self.assertRaises(ValueError):
            de.sample_masked_refinement(
                self.probs, WT, n_designs=1,
                omit_global="ACDEFGHIKLMNPQRSTVWY")

    def test_max_mutations_cap(self):
        designs = de.sample_masked_refinement(
            self.probs, WT, n_designs=10, temperature=2.0, rounds=5,
            seed=9, ca=self.ca, max_mutations=5)
        for d in designs:
            self.assertLessEqual(sum(a != b for a, b in zip(d, WT)), 5)

    def test_diversity_weight_increases_diversity(self):
        kw = dict(n_designs=16, temperature=1.0, rounds=3, seed=11,
                  ca=self.ca)
        plain = de.sample_masked_refinement(self.probs, WT, **kw)
        diverse = de.sample_masked_refinement(
            self.probs, WT, diversity_weight=3.0, **kw)
        self.assertLess(de.pairwise_identity(diverse),
                        de.pairwise_identity(plain))

    def test_wt_identity_penalty_reduces_identity(self):
        kw = dict(n_designs=16, temperature=0.5, rounds=3, seed=13,
                  ca=self.ca)
        plain = de.sample_masked_refinement(self.probs, WT, **kw)
        penalised = de.sample_masked_refinement(
            self.probs, WT, wt_identity_penalty=2.0, **kw)
        ident = lambda ds: np.mean([[a == b for a, b in zip(d, WT)]
                                    for d in ds])
        self.assertLess(ident(penalised), ident(plain))

    def test_refinement_improves_neighbour_compatibility(self):
        # The heuristic's own objective: refinement should beat the
        # independent baseline on neighbour compatibility at T=1.
        kw = dict(n_designs=24, temperature=1.0, seed=17)
        base = de.sample_independent(self.probs, WT, **kw)
        refined = de.sample_masked_refinement(
            self.probs, WT, rounds=8, remask_fraction=0.4, ca=self.ca, **kw)
        compat = lambda ds: np.mean([de.neighbour_compatibility(d, self.graph)
                                     for d in ds])
        self.assertGreater(compat(refined), compat(base))

    def test_scores_and_comparison_table(self):
        designs, meta = de.sample_masked_refinement(
            self.probs, WT, n_designs=6, rounds=3, seed=19, ca=self.ca,
            return_metadata=True)
        self.assertEqual(meta[0]["method"], de.METHOD_LABEL)
        self.assertIn("UNVALIDATED", meta[0]["warning"])
        rows = de.comparison_table(designs, WT, self.probs, graph=self.graph)
        self.assertEqual([r["rank"] for r in rows], list(range(1, 7)))
        for r in rows:
            for key in ("identity", "mean_logp", "neighbour_compatibility",
                        "mutations", "self_consistency_proxy"):
                self.assertIn(key, r)
            self.assertIn("NOT structure", r["proxy_label"])
        proxies = [r["self_consistency_proxy"] for r in rows]
        self.assertEqual(proxies, sorted(proxies, reverse=True))

    def test_fasta_provenance(self):
        designs, meta = de.sample_masked_refinement(
            self.probs, WT, n_designs=3, rounds=4, seed=23, temperature=0.7,
            ca=self.ca, return_metadata=True)
        fasta = de.format_fasta(meta, wt=WT, probs=self.probs,
                                prefix="P00698_design", include_wt=True)
        headers = [ln for ln in fasta.splitlines() if ln.startswith(">")]
        self.assertEqual(len(headers), 4)
        for h in headers[1:]:
            self.assertIn("method=masked_refinement_heuristic", h)
            self.assertIn("rounds=4", h)
            self.assertIn("seed=23", h)
            self.assertIn("temperature=0.7", h)
            self.assertIn("WARNING=unvalidated_candidate_not_folding_validated", h)
            self.assertIn("mean_logp=", h)
        seqs = [ln for ln in fasta.splitlines() if not ln.startswith(">")]
        self.assertEqual("".join(seqs[2:]), "".join(designs))

    def test_proxy_is_labelled_not_validation(self):
        out = de.self_consistency_proxy(WT, WT, self.probs, graph=self.graph)
        self.assertIn("NOT structure/folding validation", out["label"])
        self.assertTrue(0.0 <= out["proxy"] <= 1.0)

    def test_pairwise_potential_sanity(self):
        pot = de.pairwise_potential()
        self.assertEqual(pot.shape, (20, 20))
        self.assertTrue(np.allclose(pot, pot.T))
        i = de.AA_INDEX
        # Salt bridge beats same-charge; hydrophobic pair beats polar clash.
        self.assertGreater(pot[i["K"], i["E"]], pot[i["K"], i["R"]])
        self.assertGreater(pot[i["L"], i["I"]], pot[i["L"], i["E"]])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            de.sample_masked_refinement(self.probs, WT, temperature=0)
        with self.assertRaises(ValueError):
            de.sample_masked_refinement(self.probs[:-1], WT)
        with self.assertRaises(ValueError):
            de.sample_masked_refinement(self.probs, WT,
                                        remask_strategy="bogus")


if __name__ == "__main__":
    unittest.main(verbosity=2)
