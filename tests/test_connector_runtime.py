"""Phase 6 connector-runtime tests, incl. negative controls.

Run: python3 -m unittest tests.test_connector_runtime -v   (from streamlit_app/)
 or: python3 -m unittest discover -s streamlit_app/tests -p 'test_connector*'
"""
import copy
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import connector_runtime as cr  # noqa: E402
from records import EvidenceCategory, PredictionRecord, Provenance  # noqa: E402


def good_ddg(**over):
    d = {
        "kind": "ddg_kcal_mol", "value": 1.23, "unit": "kcal/mol",
        "available": True, "reason": "", "evidence": "internal",
        "warnings": [],
        "provenance": {"source": "L3 stability MLP v2",
                       "source_id": "", "url": "",
                       "method": "MLP ensemble", "evidence": "internal",
                       "retrieved_at": "", "notes": {}},
        "metadata": {"wt": "E", "mut": "A", "log_odds": -2.7,
                     "ddg_sign_convention": "negative_stabilising",
                     "effect": "destabilising"},
    }
    d.update(over)
    return d


def good_mutation_effect(**over):
    d = {
        "protein_id": "P00698",
        "provenance": {"source": "AlphaFoldDB", "status": "trained",
                       "model": "L3 ridge stability head",
                       "dataset": "Tsuboyama 2023",
                       "dataset_size": "238,203 mutations",
                       "licence": None, "notes": None},
        "schema_version": "1.0.0", "message_type": "MutationEffect",
        "position": 35, "wildtype": "E", "mutant": "A",
        "origin": "dna_mutation", "mpnn_logodds": -2.7,
        "ddg_kcal_mol": 1.23,
        "ddg_sign_convention": "negative_stabilising",
        "function_score": None, "binding_ddg_kcal_mol": None,
        "neighbors10": 20, "rsa": None,
    }
    d.update(over)
    return d


class TestPredictionRecordValidation(unittest.TestCase):
    def test_valid_ddg(self):
        r = cr.validate_prediction_record(good_ddg())
        self.assertTrue(r.ok, r.errors)

    def test_valid_records_dataclass_roundtrip(self):
        pred = PredictionRecord(
            kind="ddg_kcal_mol", value=-0.8, unit="kcal/mol",
            provenance=Provenance(source="L3 head",
                                  evidence=EvidenceCategory.INTERNAL),
            metadata={"wt": "A", "mut": "L"})
        self.assertTrue(cr.validate_prediction_record(pred).ok)
        self.assertTrue(cr.validate_any(pred.to_dict()).ok)

    def test_valid_unavailable(self):
        pred = PredictionRecord.unavailable(
            "ddg_kcal_mol", "log-odds source not ProteinMPNN",
            unit="kcal/mol")
        r = cr.validate_prediction_record(pred.to_dict())
        self.assertTrue(r.ok, r.errors)

    def test_missing_provenance_rejected(self):
        d = good_ddg()
        del d["provenance"]
        self.assertFalse(cr.validate_prediction_record(d).ok)

    def test_empty_provenance_source_rejected(self):
        d = good_ddg()
        d["provenance"]["source"] = "  "
        r = cr.validate_prediction_record(d)
        self.assertFalse(r.ok)
        self.assertTrue(any("provenance.source" in e for e in r.errors))

    def test_bad_evidence_category_rejected(self):
        d = good_ddg(evidence="probably_fine")
        d["provenance"]["evidence"] = "probably_fine"
        self.assertFalse(cr.validate_prediction_record(d).ok)

    def test_evidence_disagreement_rejected(self):
        d = good_ddg(evidence="verified")   # provenance says internal
        self.assertFalse(cr.validate_prediction_record(d).ok)

    def test_unavailable_with_value_rejected(self):
        d = good_ddg(available=False, evidence="unavailable",
                     reason="nope")
        d["provenance"]["evidence"] = "unavailable"
        self.assertFalse(cr.validate_prediction_record(d).ok)  # value=1.23

    def test_unavailable_without_reason_rejected(self):
        d = good_ddg(available=False, value=None, evidence="unavailable",
                     reason="")
        d["provenance"]["evidence"] = "unavailable"
        self.assertFalse(cr.validate_prediction_record(d).ok)

    def test_nan_and_bool_values_rejected(self):
        self.assertFalse(cr.validate_prediction_record(
            good_ddg(value=float("nan"))).ok)
        self.assertFalse(cr.validate_prediction_record(
            good_ddg(value=float("inf"))).ok)
        self.assertFalse(cr.validate_prediction_record(
            good_ddg(value=True)).ok)

    def test_ddg_wrong_unit_rejected(self):
        self.assertFalse(cr.validate_prediction_record(
            good_ddg(unit="kJ/mol")).ok)

    def test_ddg_flipped_sign_convention_rejected(self):
        d = good_ddg()
        d["metadata"]["ddg_sign_convention"] = "positive_stabilising"
        r = cr.validate_prediction_record(d)
        self.assertFalse(r.ok)
        self.assertTrue(any("sign_convention" in e for e in r.errors))

    def test_ddg_label_sign_mismatch_rejected(self):
        # +1.23 kcal/mol is destabilising; calling it stabilising is the
        # classic flipped-sign bug this guard exists to catch.
        d = good_ddg()
        d["metadata"]["effect"] = "stabilising"
        self.assertFalse(cr.validate_prediction_record(d).ok)
        d = good_ddg(value=-1.5)
        d["metadata"]["effect"] = "destabilising"
        self.assertFalse(cr.validate_prediction_record(d).ok)
        d = good_ddg(value=0.2)
        d["metadata"]["effect"] = "near-neutral"
        self.assertTrue(cr.validate_prediction_record(d).ok)

    def test_wt_equals_mut_ddg_must_be_zero(self):
        d = good_ddg()
        d["metadata"].update(wt="E", mut="E", effect="destabilising")
        self.assertFalse(cr.validate_prediction_record(d).ok)

    def test_leakage_fields_rejected_anywhere(self):
        for field_name in ("coding_dna_sequence", "cds", "mrna_sequence",
                           "native_codons", "codon_sequence_input",
                           "ptm_sites", "neighbour_amino_acid_identities",
                           "native_sequence_as_input"):
            d = good_ddg()
            d["metadata"]["nested"] = {field_name: "ATG..."}
            r = cr.validate_prediction_record(d)
            self.assertFalse(r.ok, field_name)
            self.assertTrue(any("leakage" in e for e in r.errors),
                            field_name)

    def test_probabilities_in_metadata_checked(self):
        d = good_ddg()
        d["metadata"]["probabilities"] = {"E": 0.5, "A": 0.2}  # sums 0.7
        self.assertFalse(cr.validate_prediction_record(d).ok)
        d["metadata"]["probabilities"] = {"E": 0.8, "A": 0.2}
        self.assertTrue(cr.validate_prediction_record(d).ok)


class TestConnectorPayloadValidation(unittest.TestCase):
    def test_valid_mutation_effect(self):
        r = cr.validate_connector_payload(good_mutation_effect())
        self.assertTrue(r.ok, r.errors)
        self.assertTrue(r.schema_source)  # json_schema:... or embedded

    def test_embedded_schema_path(self):
        # Point schema_dir at a nonexistent dir -> embedded mirror must
        # still validate (deployed app has no platform/ tree).
        r = cr.validate_connector_payload(
            good_mutation_effect(), schema_dir="/nonexistent-xyz")
        self.assertTrue(r.ok, r.errors)
        self.assertEqual(r.schema_source, "embedded_v1.0.0")
        bad = good_mutation_effect(ddg_sign_convention="positive_stabilising")
        self.assertFalse(cr.validate_connector_payload(
            bad, schema_dir="/nonexistent-xyz").ok)

    def test_schema_version_mismatch_rejected(self):
        self.assertFalse(cr.validate_connector_payload(
            good_mutation_effect(schema_version="0.9.0")).ok)
        d = good_mutation_effect()
        del d["schema_version"]
        self.assertFalse(cr.validate_connector_payload(d).ok)

    def test_unknown_message_type_rejected(self):
        self.assertFalse(cr.validate_connector_payload(
            good_mutation_effect(message_type="Telepathy")).ok)

    def test_bad_provenance_status_rejected(self):
        d = good_mutation_effect()
        d["provenance"]["status"] = "vibes"
        self.assertFalse(cr.validate_connector_payload(d).ok)

    def test_missing_protein_id_rejected(self):
        self.assertFalse(cr.validate_connector_payload(
            good_mutation_effect(protein_id="")).ok)

    def test_leakage_in_connector_payload_rejected(self):
        d = good_mutation_effect()
        d["coding_dna_sequence"] = "ATGGCT..."
        r = cr.validate_connector_payload(d)
        self.assertFalse(r.ok)
        self.assertTrue(any("leakage" in e or "forbidden" in e
                            for e in r.errors))

    def test_designed_codon_sequence_only_in_designed_protein(self):
        design = {
            "protein_id": "P00698",
            "provenance": {"source": "ProteinMPNN", "status": "prototype",
                           "model": None, "dataset": None,
                           "dataset_size": None, "licence": None,
                           "notes": None},
            "schema_version": "1.0.0", "message_type": "DesignedProtein",
            "design_id": "P00698-design-001",
            "parent_protein_id": "P00698", "sequence": "KVFGRCELAA",
            "design_method": "proteinmpnn_sample",
            "sampling_temperature": 0.1, "fixed_positions": [],
            "native_recovery": 0.5, "mean_confidence": None,
            "predicted_ddg_vs_parent": None,
            "codon_design_host": "E. coli",
            "designed_codon_sequence": "AAAGTGTTTGGTCGTTGT",
            "experimentally_validated": False, "warnings": [],
        }
        self.assertTrue(cr.validate_connector_payload(design).ok)
        # Same field smuggled into a MutationEffect is still fine as a key
        # name only if it were an input -- it is not in the forbidden set,
        # but a raw codon_sequence input is:
        d = good_mutation_effect()
        d["codon_sequence"] = "AAAGTG"
        self.assertFalse(cr.validate_connector_payload(d).ok)

    def test_sequence_probabilities_sum_and_top(self):
        payload = cr.probabilities_to_sequence_probabilities(
            {"E": 0.766, "D": 0.120, "Q": 0.060, "A": 0.054},
            protein_id="P00698", position=35, source="ProteinMPNN",
            model="v_48_020")
        self.assertEqual(payload["top_aa"], "E")
        bad = copy.deepcopy(payload)
        bad["probabilities"] = {"E": 0.5, "D": 0.1}
        self.assertFalse(cr.validate_connector_payload(bad).ok)
        warn = copy.deepcopy(payload)
        warn["top_aa"] = "D"
        r = cr.validate_connector_payload(warn)
        self.assertTrue(r.ok)
        self.assertTrue(any("argmax" in w for w in r.warnings))

    def test_environment_cytosol_ph_rejected(self):
        payload = {
            "protein_id": "P00698",
            "provenance": {"source": "L4", "status": "null", "model": None,
                           "dataset": None, "dataset_size": None,
                           "licence": None, "notes": None},
            "schema_version": "1.0.0", "message_type": "EnvironmentContext",
            "organism": "Gallus gallus", "topt_c": 41.0,
            "temperature_c": None, "ph": 2.0, "compartment": "cytosol",
            "pressure_atm": None, "adapter_lambda": 0.0, "delta_nll": None,
        }
        self.assertFalse(cr.validate_connector_payload(payload).ok)
        payload["compartment"] = "secreted"
        self.assertTrue(cr.validate_connector_payload(payload).ok)

    def test_macroscopic_clinical_claim_rejected(self):
        payload = {
            "protein_id": "P00698",
            "provenance": {"source": "L6", "status": "prototype",
                           "model": None, "dataset": None,
                           "dataset_size": None, "licence": None,
                           "notes": None},
            "schema_version": "1.0.0", "message_type": "MacroscopicEffect",
            "position": 56, "wildtype": "I", "mutant": "T",
            "aggregation_propensity_delta": -0.076, "exposure": 0.9,
            "coupled_aggregation_delta": 0.423, "lof_composite": 0.719,
            "gof_flag": False, "clinical_claim": True,
        }
        self.assertFalse(cr.validate_connector_payload(payload).ok)

    def test_platform_examples_if_present(self):
        here = os.path.dirname(os.path.abspath(__file__))
        ex_dir = os.path.normpath(os.path.join(
            here, "..", "..", "platform", "connectors", "examples"))
        if not os.path.isdir(ex_dir):
            self.skipTest("platform/connectors/examples not in this tree")
        import json
        for name in sorted(os.listdir(ex_dir)):
            if name.endswith(".json"):
                with open(os.path.join(ex_dir, name)) as fh:
                    payload = json.load(fh)
                r = cr.validate_connector_payload(payload)
                self.assertTrue(r.ok, f"{name}: {r.errors}")


class TestConvertersAndBatch(unittest.TestCase):
    def test_prediction_to_mutation_effect(self):
        payload = cr.prediction_record_to_mutation_effect(
            good_ddg(), protein_id="P00698", position=35,
            wildtype="E", mutant="A", neighbors10=20, mpnn_logodds=-2.7)
        self.assertEqual(payload["ddg_kcal_mol"], 1.23)
        self.assertEqual(payload["provenance"]["status"], "trained")
        self.assertTrue(cr.validate_any(payload).ok)

    def test_unavailable_prediction_converts_to_null_ddg(self):
        pred = PredictionRecord.unavailable(
            "ddg_kcal_mol", "own-GNN log-odds, head not calibrated",
            unit="kcal/mol")
        payload = cr.prediction_record_to_mutation_effect(
            pred.to_dict(), protein_id="P00698", position=35,
            wildtype="E", mutant="A")
        self.assertIsNone(payload["ddg_kcal_mol"])
        self.assertEqual(payload["provenance"]["status"], "pending")
        self.assertIn("own-GNN", payload["provenance"]["notes"])

    def test_converter_rejects_non_ddg_and_invalid(self):
        with self.assertRaises(cr.ConnectorRuntimeError):
            cr.prediction_record_to_mutation_effect(
                good_ddg(kind="aggregation_score", unit="a.u."),
                protein_id="P00698", position=1, wildtype="E", mutant="A")
        bad = good_ddg()
        bad["metadata"]["coding_dna_sequence"] = "ATG"
        with self.assertRaises(cr.ConnectorRuntimeError):
            cr.prediction_record_to_mutation_effect(
                bad, protein_id="P00698", position=1,
                wildtype="E", mutant="A")

    def test_assert_valid_and_batch(self):
        self.assertTrue(cr.assert_valid(good_ddg()).ok)
        with self.assertRaises(cr.ConnectorRuntimeError):
            cr.assert_valid(good_ddg(value=math.nan))
        results = cr.validate_batch([good_ddg(), good_mutation_effect(),
                                     good_ddg(evidence="nope")])
        self.assertEqual([r.ok for r in results], [True, True, False])


if __name__ == "__main__":
    unittest.main()
