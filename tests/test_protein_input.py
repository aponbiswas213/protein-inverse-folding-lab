"""Parser/validation tests: PDB, mmCIF, FASTA, records, quality report."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from helpers import (cif_residue, cif_row, pdb_atom, pdb_residue,  # noqa: E402
                     simple_cif, simple_pdb, MMCIF_HEADER)

import protein_input as pi  # noqa: E402
import protein_core as pc  # noqa: E402
from records import EvidenceCategory, PredictionRecord  # noqa: E402


class TestPdbParser(unittest.TestCase):
    def test_valid_pdb_legacy_dict_keys_preserved(self):
        parsed = pc.parse_pdb_text(simple_pdb(6))
        for key in ("seq", "aa3", "nums", "ca", "backbone", "atoms",
                    "atom_res", "atom_el", "atom_name", "plddt", "neigh",
                    "chains", "chain"):
            self.assertIn(key, parsed)
        self.assertEqual(parsed["seq"], "ACDEFG")
        self.assertEqual(parsed["ca"].shape, (6, 3))
        # additive keys
        for key in ("warnings", "ligands", "confidence_source",
                    "insertion_codes", "quality", "provenance"):
            self.assertIn(key, parsed)

    def test_multi_chain_default_largest_and_explicit_select(self):
        text = simple_pdb(3, chain="A") + simple_pdb(6, chain="B")
        record = pi.parse_pdb_record(text)
        self.assertEqual(record.chain_ids, ["A", "B"])
        self.assertEqual(record.default_chain().chain_id, "B")
        self.assertEqual(len(record.sequence("A")), 3)
        legacy = pc.parse_pdb_text(text, chain="A")
        self.assertEqual(len(legacy["seq"]), 3)
        self.assertEqual(legacy["chains"], ["A", "B"])
        with self.assertRaises(ValueError):
            pc.parse_pdb_text(text, chain="Z")

    def test_multi_model_first_only_with_warning(self):
        text = ("MODEL        1\n" + simple_pdb(4)
                + "ENDMDL\nMODEL        2\n" + simple_pdb(4, start=50)
                + "ENDMDL\nEND\n")
        record = pi.parse_pdb_record(text)
        self.assertEqual(record.models_seen, 2)
        self.assertEqual(len(record.sequence()), 4)
        self.assertEqual(record.chains[0].residues[0].resnum, 1)
        self.assertTrue(any("only the first model" in w
                            for w in record.warnings))

    def test_altloc_highest_occupancy_wins(self):
        lines = pdb_residue("ALA", resnum=1, atoms=("N", "C", "O"))
        lines.append(pdb_atom(atom="CA", altloc="A", resnum=1,
                              xyz=(1.0, 0.0, 0.0), occ=0.3))
        lines.append(pdb_atom(atom="CA", altloc="B", resnum=1,
                              xyz=(9.0, 0.0, 0.0), occ=0.7))
        lines += pdb_residue("GLY", resnum=2, base=4.0)
        record = pi.parse_pdb_record("\n".join(lines))
        res = record.chains[0].residues[0]
        self.assertEqual(res.atoms["CA"], (9.0, 0.0, 0.0))
        self.assertEqual(sorted(res.altlocs_seen), ["A", "B"])
        self.assertTrue(any("alternate-location" in w
                            for w in record.warnings))

    def test_insertion_codes_preserved(self):
        lines = (pdb_residue("ALA", resnum=10, base=0)
                 + pdb_residue("CYS", resnum=10, icode="A", base=4)
                 + pdb_residue("ASP", resnum=11, base=8))
        record = pi.parse_pdb_record("\n".join(lines))
        self.assertEqual(record.sequence(), "ACD")
        self.assertEqual([r.insertion_code
                          for r in record.chains[0].residues], ["", "A", ""])
        legacy = record.to_legacy_dict()
        self.assertEqual(legacy["insertion_codes"], ["", "A", ""])
        self.assertEqual(list(legacy["nums"]), [10, 10, 11])

    def test_missing_ca_and_backbone_warned(self):
        lines = (pdb_residue("ALA", resnum=1, atoms=("N", "C", "O"))  # no CA
                 + pdb_residue("CYS", resnum=2, base=4, atoms=("CA", "CB"))
                 + pdb_residue("ASP", resnum=3, base=8))
        record = pi.parse_pdb_record("\n".join(lines))
        self.assertEqual(record.sequence(), "CD")  # CA-less residue excluded
        joined = " ".join(record.warnings)
        self.assertIn("no CA atom", joined)
        self.assertIn("missing backbone", joined)
        quality = record.quality_report()
        self.assertEqual(len(quality.residues_missing_ca), 1)
        self.assertEqual(len(quality.residues_missing_backbone), 1)

    def test_ligand_metal_water_preserved_not_dropped(self):
        lines = simple_pdb(4).splitlines()
        lines.append(pdb_atom(record="HETATM", atom="C1", resname="HEM",
                              resnum=101, xyz=(1, 1, 1), element="C"))
        lines.append(pdb_atom(record="HETATM", atom="FE", resname="HEM",
                              resnum=101, xyz=(2, 1, 1), element="FE"))
        lines.append(pdb_atom(record="HETATM", atom="ZN", resname="ZN",
                              resnum=102, xyz=(3, 1, 1), element="ZN"))
        lines.append(pdb_atom(record="HETATM", atom="O", resname="HOH",
                              resnum=103, xyz=(4, 1, 1), element="O"))
        record = pi.parse_pdb_record("\n".join(lines))
        kinds = {lig.resname: lig.kind for lig in record.ligands}
        self.assertEqual(kinds, {"HEM": "ligand", "ZN": "metal/ion",
                                 "HOH": "water"})
        self.assertTrue(any("HETATM groups preserved" in w
                            for w in record.warnings))
        quality = record.quality_report()
        self.assertEqual(quality.n_waters, 1)
        self.assertEqual(len(quality.ligands), 2)

    def test_mse_hetatm_mapped_and_flagged(self):
        lines = (pdb_residue("ALA", resnum=1)
                 + pdb_residue("MSE", resnum=2, base=4, record="HETATM",
                               atoms=("N", "CA", "C", "O", "SE"))
                 + pdb_residue("GLY", resnum=3, base=8))
        record = pi.parse_pdb_record("\n".join(lines))
        self.assertEqual(record.sequence(), "AMG")
        self.assertTrue(record.chains[0].residues[1].is_nonstandard)
        self.assertTrue(any("MSE" in w for w in record.warnings))

    def test_unknown_residue_kept_as_x_flagged(self):
        lines = (pdb_residue("ALA", resnum=1)
                 + pdb_residue("UNK", resnum=2, base=4)
                 + pdb_residue("GLY", resnum=3, base=8))
        record = pi.parse_pdb_record("\n".join(lines))
        self.assertEqual(record.sequence(), "AXG")
        self.assertTrue(any("Non-standard residue UNK" in w
                            for w in record.warnings))

    def test_numbering_gap_and_seqres_missing(self):
        lines = ["SEQRES   1 A   10  ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU"]
        lines += pdb_residue("ALA", resnum=1)
        lines += pdb_residue("CYS", resnum=2, base=4)
        lines += pdb_residue("ASP", resnum=7, base=8)  # gap 3-6
        record = pi.parse_pdb_record("\n".join(lines))
        quality = record.quality_report()
        self.assertEqual(len(quality.numbering_gaps), 1)
        self.assertIn("4 residue(s) absent", quality.numbering_gaps[0])
        self.assertTrue(any("SEQRES declares 10" in w
                            for w in record.warnings))

    def test_confidence_source_labelling(self):
        unknown = pi.parse_pdb_record(simple_pdb(4))
        self.assertEqual(unknown.confidence_source, "unknown")
        self.assertTrue(any("not assumed to be pLDDT" in w
                            for w in unknown.warnings))
        af = pi.parse_pdb_record(simple_pdb(4), source_hint="alphafold")
        self.assertEqual(af.confidence_source, "pLDDT")
        exp = pi.parse_pdb_record(simple_pdb(4), source_hint="experimental")
        self.assertEqual(exp.confidence_source, "B-factor")
        header = ("TITLE     ALPHAFOLD MONOMER V2.0 PREDICTION FOR X\n"
                  + simple_pdb(4))
        self.assertEqual(pi.parse_pdb_record(header).confidence_source,
                         "pLDDT")

    def test_corrupt_pdb_raises(self):
        with self.assertRaises(pi.CorruptInputError):
            pi.parse_pdb_record("hello world\nnot a pdb\n")
        with self.assertRaises(pi.CorruptInputError):
            pi.parse_pdb_record("ATOM      1  CA  ALA A   1    garbage\n")

    def test_malformed_line_warned_not_fatal(self):
        text = simple_pdb(4) + "ATOM      999  CA  ALA A  99    garbage\n"
        record = pi.parse_pdb_record(text)
        self.assertEqual(len(record.sequence()), 4)
        self.assertTrue(any("malformed" in w for w in record.warnings))


class TestMmcifParser(unittest.TestCase):
    def test_valid_mmcif(self):
        record = pi.parse_mmcif_record(simple_cif(4), source_hint="experimental")
        self.assertEqual(record.sequence(), "ACDE")
        self.assertEqual(record.format, "mmcif")
        self.assertEqual(record.confidence_source, "B-factor")
        legacy = pc.parse_mmcif_text(simple_cif(4))
        self.assertEqual(legacy["seq"], "ACDE")
        self.assertEqual(legacy["ca"].shape, (4, 3))

    def test_auth_numbering_preferred_over_label(self):
        rows = []
        for i, comp in enumerate(["ALA", "CYS", "ASP"]):
            for atom in ("N", "CA", "C", "O"):
                rows.append(cif_row(atom=atom, comp=comp, label_asym="X",
                                    label_seq=i + 1, auth_seq=101 + i,
                                    auth_asym="A", xyz=(i * 4.0, 0, 0)))
        record = pi.parse_mmcif_record(MMCIF_HEADER + "\n".join(rows))
        self.assertEqual(record.chain_ids, ["A"])
        self.assertEqual([r.resnum for r in record.chains[0].residues],
                         [101, 102, 103])

    def test_mmcif_multi_model_altloc_ligand_insertion(self):
        rows = cif_residue("ALA", seq=1)
        # altloc CA pair for residue 2: B occupancy higher
        rows += cif_residue("CYS", seq=2, base=4, atoms=("N", "C", "O"))
        rows.append(cif_row(atom="CA", alt="A", comp="CYS", label_seq=2,
                            xyz=(5, 0, 0), occ=0.2))
        rows.append(cif_row(atom="CA", alt="B", comp="CYS", label_seq=2,
                            xyz=(9, 0, 0), occ=0.8))
        rows += cif_residue("ASP", seq=3, base=8)
        # insertion-coded residue 3A
        for atom in ("N", "CA", "C", "O"):
            rows.append(cif_row(atom=atom, comp="GLU", label_seq=3,
                                icode="A", xyz=(12, 0, 0)))
        rows.append(cif_row(group="HETATM", atom="ZN", comp="ZN",
                            label_seq=201, element="ZN", xyz=(1, 2, 3)))
        # second model must be ignored
        rows += cif_residue("ALA", seq=1, base=99, model=2)
        record = pi.parse_mmcif_record(MMCIF_HEADER + "\n".join(rows))
        self.assertEqual(record.models_seen, 2)
        self.assertEqual(record.sequence(), "ACDE")
        self.assertEqual(record.chains[0].residues[1].atoms["CA"],
                         (9.0, 0.0, 0.0))
        self.assertEqual(record.chains[0].residues[3].insertion_code, "A")
        self.assertEqual([lig.kind for lig in record.ligands], ["metal/ion"])
        self.assertTrue(any("first model" in w for w in record.warnings))

    def test_corrupt_mmcif_raises(self):
        with self.assertRaises(pi.CorruptInputError):
            pi.parse_mmcif_record("data_x\n_entry.id X\n")
        with self.assertRaises(pi.CorruptInputError):
            pi.parse_mmcif_record("not cif at all")


class TestFastaAndSequence(unittest.TestCase):
    def test_uniprot_header_parse(self):
        records = pi.parse_fasta(
            ">sp|P00698|LYSC_CHICK Lysozyme C OS=Gallus gallus OX=9031 "
            "GN=LYZ PE=1 SV=1\nKVFGRCELAAAMKRHGLDNY\n")
        r = records[0]
        self.assertEqual((r.accession, r.entry_id, r.gene, r.organism),
                         ("P00698", "LYSC_CHICK", "LYZ", "Gallus gallus"))
        self.assertEqual(r.name, "Lysozyme C")
        self.assertEqual(r.length, 20)

    def test_multi_record_and_duplicates_flagged(self):
        text = (">prot1 first\nACDEFGHIKL\n"
                ">prot1 duplicate accession\nACDEFGHIKL\n"
                ">prot2 same sequence\nACDEFGHIKL\n")
        records = pi.parse_fasta(text)
        self.assertEqual(len(records), 3)
        self.assertTrue(any("Duplicate accession" in w
                            for w in records[1].warnings))
        self.assertTrue(any("Duplicate sequence" in w
                            for w in records[2].warnings))

    def test_invalid_characters_report_positions(self):
        with self.assertRaises(pi.InputValidationError) as ctx:
            pi.validate_sequence("ACDE1FG!IK")  # digit stripped, ! invalid
        self.assertIn("! at position", str(ctx.exception))
        with self.assertRaises(pi.InputValidationError):
            pi.parse_fasta(">x\nACDE*FGHIKL\n")  # internal stop

    def test_ambiguous_codes_flagged_not_rejected(self):
        seq, warnings = pi.validate_sequence("ACDXBZJUO")
        self.assertEqual(seq, "ACDXBZJUO")
        self.assertTrue(any("Ambiguous" in w for w in warnings))
        with self.assertRaises(pi.InputValidationError):
            pi.validate_sequence("ACDX", allow_ambiguous=False)

    def test_terminal_stop_stripped_lowercase_and_numbering(self):
        seq, warnings = pi.validate_sequence("acdefghikl*")
        self.assertEqual(seq, "ACDEFGHIKL")
        self.assertTrue(any("stop" in w for w in warnings))
        seq2, _ = pi.validate_sequence("1 ACDE FGHIKL 20")
        self.assertEqual(seq2, "ACDEFGHIKL")

    def test_empty_and_headerless_fasta(self):
        with self.assertRaises(pi.CorruptInputError):
            pi.parse_fasta("")
        with self.assertRaises(pi.CorruptInputError):
            pi.parse_fasta("ACDEFGHIKL\n")  # sequence before header
        with self.assertRaises(pi.CorruptInputError):
            pi.parse_fasta(">empty\n>other\nACDEFGHIKL\n")
        with self.assertRaises(pi.InputValidationError):
            pi.validate_sequence("   ")

    def test_raw_sequence_and_autodetect(self):
        records = pi.parse_sequence_input("acdefghikl\nmnpqrstvwy")
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].sequence, "ACDEFGHIKLMNPQRSTVWY")
        self.assertEqual(len(pi.parse_sequence_input(
            ">a\nACDEFGHIKL\n>b\nMNPQRSTVWY\n")), 2)


class TestValidationAndDispatch(unittest.TestCase):
    def test_oversized_rejected(self):
        with self.assertRaises(pi.FileTooLargeError):
            pi.validate_upload(b"A" * 1000, filename="x.pdb", max_bytes=100)

    def test_binary_and_empty_rejected(self):
        with self.assertRaises(pi.CorruptInputError):
            pi.validate_upload(b"\x89PNG\x00\x00binary", filename="x.pdb")
        with self.assertRaises(pi.CorruptInputError):
            pi.validate_upload(b"   \n", filename="x.pdb")

    def test_sniffing_and_extension_mismatch_warning(self):
        self.assertEqual(pi.sniff_format(simple_pdb()), "pdb")
        self.assertEqual(pi.sniff_format(simple_cif()), "mmcif")
        self.assertEqual(pi.sniff_format(">a\nACDE\n"), "fasta")
        self.assertEqual(pi.sniff_format("ACDEFGHIKLMNPQ"), "raw_sequence")
        validated = pi.validate_upload(simple_cif().encode(), filename="x.pdb")
        self.assertEqual(validated.format, "mmcif")  # content wins
        self.assertTrue(any("content looks like mmcif" in w
                            for w in validated.warnings))

    def test_unsupported_content(self):
        with self.assertRaises(pi.UnsupportedFormatError):
            pi.validate_upload(b"the quick brown fox jumps over 12345",
                               filename="x.txt")

    def test_load_input_bytes_dispatch(self):
        structure = pi.load_input_bytes(simple_pdb(4).encode(), "a.ent")
        self.assertEqual(structure.sequence(), "ACDE")
        cif = pi.load_input_bytes(simple_cif(4).encode(), "a.cif")
        self.assertEqual(cif.format, "mmcif")
        fasta = pi.load_input_bytes(b">a desc\nACDEFGHIKL\n", "a.faa")
        self.assertEqual(fasta[0].accession, "a")
        with self.assertRaises(pi.UnsupportedFormatError):
            pi.parse_structure_bytes(b">a\nACDEFGHIKL\n", "a.fasta")


class TestRecordsAndQuality(unittest.TestCase):
    def test_evidence_categories_and_unavailable_prediction(self):
        pred = PredictionRecord.unavailable("ddg_kcal_mol", "no source")
        self.assertFalse(pred.available)
        self.assertIsNone(pred.value)
        self.assertEqual(pred.evidence, EvidenceCategory.UNAVAILABLE)
        self.assertEqual(pred.to_dict()["evidence"], "unavailable")

    def test_quality_report_fields(self):
        text = simple_pdb(4, chain="A") + simple_pdb(3, chain="B")
        record = pi.parse_pdb_record(text, source_hint="experimental")
        report = pi.structural_quality_report(record)
        self.assertEqual(report.n_chains, 2)
        self.assertEqual(report.n_residues, 7)
        self.assertEqual(report.n_ca_residues, 7)
        self.assertEqual(report.confidence_source, "B-factor")
        self.assertAlmostEqual(report.confidence_mean, 50.0)
        lines = report.summary_lines()
        self.assertTrue(any("2 chain(s)" in ln for ln in lines))
        d = record.to_dict()
        self.assertEqual(d["provenance"]["evidence"], "external")


if __name__ == "__main__":
    unittest.main()
