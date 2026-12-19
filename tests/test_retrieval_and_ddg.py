"""Retrieval (mocked network) + L3 ΔΔG feature-source guard tests.

No live network: every fetcher is a fixture/mock. An optional live smoke
test is skipped unless PROTEIN_LAB_LIVE_SMOKE=1 is set.
"""
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from helpers import simple_cif, simple_pdb  # noqa: E402

import protein_input as pi  # noqa: E402
import protein_core as pc  # noqa: E402
from records import EvidenceCategory, TaggedLogOdds  # noqa: E402

UNIPROT_SEARCH_FIXTURE = {
    "results": [
        {
            "primaryAccession": "P00698",
            "uniProtkbId": "LYSC_CHICK",
            "entryType": "UniProtKB reviewed (Swiss-Prot)",
            "proteinDescription": {"recommendedName": {
                "fullName": {"value": "Lysozyme C"}}},
            "genes": [{"geneName": {"value": "LYZ"}}],
            "organism": {"scientificName": "Gallus gallus"},
            "sequence": {"length": 147, "value": "MRSLLILVLCFLPLAALGKVFGR"},
        },
        {
            "primaryAccession": "P61626",
            "uniProtkbId": "LYSC_HUMAN",
            "entryType": "UniProtKB reviewed (Swiss-Prot)",
            "proteinDescription": {"recommendedName": {
                "fullName": {"value": "Lysozyme C"}}},
            "genes": [{"geneName": {"value": "LYZ"}}],
            "organism": {"scientificName": "Homo sapiens"},
            "sequence": {"length": 148, "value": "MKALIVLGLVLSVTVQGKVFER"},
        },
        {
            "primaryAccession": "A0A000",
            "uniProtkbId": "A0A000_XENLA",
            "entryType": "UniProtKB unreviewed (TrEMBL)",
            "proteinDescription": {"submissionNames": [
                {"fullName": {"value": "Lysozyme-like"}}]},
            "genes": [],
            "organism": {"scientificName": "Xenopus laevis"},
            "sequence": {"length": 140},
        },
    ]
}


def recording_fetcher(responses):
    """Mock fetcher: maps URL substring -> payload, records requested URLs."""
    calls = []

    def fetch(url):
        calls.append(url)
        for key, payload in responses.items():
            if key in url:
                return payload
        raise AssertionError(f"Unexpected URL fetched in test: {url}")

    fetch.calls = calls
    return fetch


class TestUniProtSearch(unittest.TestCase):
    def test_disambiguation_list_not_auto_chosen(self):
        fetch = recording_fetcher(
            {"rest.uniprot.org": json.dumps(UNIPROT_SEARCH_FIXTURE)})
        candidates = pi.search_uniprot_candidates(
            name="lysozyme C", gene="LYZ", fetcher=fetch)
        # Both same-name/same-gene hits returned; caller must disambiguate.
        self.assertEqual(len(candidates), 3)
        first, second, third = candidates
        self.assertEqual((first.accession, first.gene, first.organism,
                          first.length, first.reviewed),
                         ("P00698", "LYZ", "Gallus gallus", 147, True))
        self.assertEqual(second.organism, "Homo sapiens")
        self.assertFalse(third.reviewed)
        self.assertIn("gene LYZ", first.disambiguation_label())
        self.assertEqual(first.evidence, EvidenceCategory.EXTERNAL)
        url = fetch.calls[0]
        self.assertIn("protein_name", url)
        self.assertIn("gene", url)
        self.assertIn("gene_names", url)  # fields request includes gene

    def test_query_builder(self):
        q = pi.build_uniprot_search_query(
            name="lysozyme", organism="Homo sapiens", reviewed_only=True)
        self.assertIn('(protein_name:"lysozyme")', q)
        self.assertIn('(organism_name:"Homo sapiens")', q)
        self.assertIn("(reviewed:true)", q)
        with self.assertRaises(pi.InputValidationError):
            pi.build_uniprot_search_query()

    def test_parse_search_json_directly(self):
        records = pi.parse_uniprot_search_json(UNIPROT_SEARCH_FIXTURE)
        self.assertEqual([r.accession for r in records],
                         ["P00698", "P61626", "A0A000"])
        with self.assertRaises(pi.RetrievalError):
            pi.parse_uniprot_search_json({"nope": []})

    def test_fetch_accession(self):
        entry = UNIPROT_SEARCH_FIXTURE["results"][0]
        fetch = recording_fetcher({"P00698": json.dumps(entry)})
        record = pi.fetch_uniprot_accession("p00698", fetcher=fetch)
        self.assertEqual(record.accession, "P00698")
        self.assertTrue(record.sequence.startswith("MRSLL"))
        self.assertIn("/uniprotkb/P00698", fetch.calls[0])

    def test_invalid_accession_rejected_without_network(self):
        def fetch(url):
            raise AssertionError("network must not be touched")
        for bad in ("", "P00698;DROP", "../etc", "a b"):
            with self.assertRaises(pi.InputValidationError):
                pi.fetch_uniprot_accession(bad, fetcher=fetch)


class TestRcsbAndAlphaFoldFetch(unittest.TestCase):
    def test_fetch_rcsb_mmcif_and_pdb(self):
        fetch = recording_fetcher({"files.rcsb.org": simple_cif(4)})
        record = pi.fetch_rcsb_structure("1lyz", fetcher=fetch)
        self.assertEqual(fetch.calls[0],
                         "https://files.rcsb.org/download/1LYZ.cif")
        self.assertEqual(record.confidence_source, "B-factor")
        self.assertEqual(record.provenance.source, "RCSB PDB")
        self.assertEqual(record.sequence(), "ACDE")

        fetch_pdb = recording_fetcher({"files.rcsb.org": simple_pdb(4)})
        record_pdb = pi.fetch_rcsb_structure("1LYZ", fmt="pdb",
                                             fetcher=fetch_pdb)
        self.assertTrue(fetch_pdb.calls[0].endswith("/1LYZ.pdb"))
        self.assertEqual(record_pdb.format, "pdb")

    def test_invalid_pdb_id_rejected_without_network(self):
        def fetch(url):
            raise AssertionError("network must not be touched")
        for bad in ("", "LYZ", "1LYZZ", "abcd"):
            with self.assertRaises(pi.InputValidationError):
                pi.fetch_rcsb_structure(bad, fetcher=fetch)

    def test_fetch_alphafold_protein_plddt_labelled(self):
        api = [{
            "entryId": "AF-P00698-F1",
            "uniprotAccession": "P00698",
            "uniprotDescription": "Lysozyme C",
            "organismScientificName": "Gallus gallus",
            "pdbUrl": "https://alphafold.ebi.ac.uk/files/AF-P00698-F1-model.pdb",
        }]
        fetch = recording_fetcher({
            "api/prediction": json.dumps(api),
            "model.pdb": simple_pdb(6, b=91.0),
        })
        record = pi.fetch_alphafold_protein("P00698", fetcher=fetch)
        self.assertEqual(record.accession, "P00698")
        self.assertEqual(record.structure.confidence_source, "pLDDT")
        self.assertEqual(record.structure.provenance.source, "AlphaFold DB")
        self.assertEqual(record.sequence, "ACDEFG")
        structure = pi.fetch_alphafold_structure("P00698", fetcher=fetch)
        self.assertEqual(structure.confidence_source, "pLDDT")

    def test_alphafold_missing_model(self):
        fetch = recording_fetcher({"api/prediction": "[]"})
        with self.assertRaises(pi.RetrievalError):
            pi.fetch_alphafold_protein("P00698", fetcher=fetch)


class TestDdgSourceGuard(unittest.TestCase):
    def test_proteinmpnn_source_computes_known_value(self):
        # Expected value cross-checked against app.py's predict_ddg formula.
        pred = pi.predict_ddg_checked("A", "V", -1.0, 10,
                                      log_odds_source="proteinmpnn")
        self.assertTrue(pred.available)
        self.assertAlmostEqual(pred.value, -0.06428254548346535, places=12)
        self.assertEqual(pred.evidence, EvidenceCategory.INTERNAL)
        self.assertEqual(pred.unit, "kcal/mol")

    def test_own_gnn_source_unavailable_not_a_number(self):
        for source in ("own_gnn", "apon_gnn", "ligandmpnn", "unknown",
                       None, "some_other_model"):
            pred = pi.predict_ddg_checked("A", "V", -1.0, 10,
                                          log_odds_source=source)
            self.assertFalse(pred.available, source)
            self.assertIsNone(pred.value, source)
            self.assertEqual(pred.evidence, EvidenceCategory.UNAVAILABLE)
            self.assertIn("ProteinMPNN", pred.reason)

    def test_tagged_log_odds_carries_source(self):
        probs = [[0.01] * 20 for _ in range(3)]
        probs[1][0] = 0.5    # A
        probs[1][19] = 0.05  # V (AA order ...VWY: V is index 17)
        probs[1][17] = 0.05
        tagged = pi.log_odds_from_probs(probs, "A", "V", 1, source="own_gnn")
        self.assertIsInstance(tagged, TaggedLogOdds)
        pred = pi.predict_ddg_checked("A", "V", tagged, 10)
        self.assertFalse(pred.available)
        tagged_mpnn = pi.log_odds_from_probs(probs, "A", "V", 1,
                                             source="ProteinMPNN")
        self.assertTrue(pi.predict_ddg_checked(
            "A", "V", tagged_mpnn, 10).available)

    def test_wt_equals_mut_and_nonstandard(self):
        pred = pi.predict_ddg_checked("A", "A", 0.0, 10,
                                      log_odds_source="proteinmpnn")
        self.assertEqual(pred.value, 0.0)
        pred_x = pi.predict_ddg_checked("X", "A", 0.0, 10,
                                        log_odds_source="proteinmpnn")
        self.assertFalse(pred_x.available)

    def test_additive_ddg_source_guard_and_sum(self):
        probs = [[1.0 / 20] * 20 for _ in range(4)]
        burial = [10, 12, 8, 15]
        blocked = pi.additive_ddg_checked(
            "ACDE", "AVDE", probs, burial, log_odds_source="own_gnn")
        self.assertFalse(blocked.available)
        self.assertIsNone(blocked.value)
        ok = pi.additive_ddg_checked(
            "ACDE", "AVDF", probs, burial, log_odds_source="proteinmpnn")
        self.assertTrue(ok.available)
        self.assertEqual(ok.metadata["n_mutations"], 2)
        single = pi.predict_ddg_checked(
            "C", "V", pi.log_odds_from_probs(probs, "C", "V", 1,
                                             "proteinmpnn"), 12)
        single2 = pi.predict_ddg_checked(
            "E", "F", pi.log_odds_from_probs(probs, "E", "F", 3,
                                             "proteinmpnn"), 15)
        self.assertAlmostEqual(ok.value, single.value + single2.value)
        self.assertTrue(any("epistasis" in w for w in ok.warnings))

    def test_core_reexports_guard(self):
        self.assertIs(pc.predict_ddg_checked, pi.predict_ddg_checked)
        self.assertIs(pc.search_uniprot_candidates,
                      pi.search_uniprot_candidates)


@unittest.skipUnless(os.environ.get("PROTEIN_LAB_LIVE_SMOKE") == "1",
                     "live smoke only with PROTEIN_LAB_LIVE_SMOKE=1")
class TestLiveSmoke(unittest.TestCase):
    def test_live_uniprot_search(self):
        candidates = pi.search_uniprot_candidates(
            name="lysozyme C", organism="Gallus gallus", size=3)
        self.assertTrue(candidates)


if __name__ == "__main__":
    unittest.main()
