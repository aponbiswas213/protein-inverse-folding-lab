"""App integration tests (phases 1-3): generalized input workspace wiring.

Streamlit AppTest, network mocked at the protein_core boundary (the app
calls pc.search_uniprot_candidates / pc.fetch_* at runtime, so patching
those attributes replaces all network access). No live network is used.
Covers: default library render, every input-mode render, search
disambiguation (never auto-choose), direct UniProt/PDB/AlphaFold IDs,
upload structure/FASTA/invalid, paste sequence/FASTA/invalid,
probs_source tagging (proteinmpnn vs own_gnn), ΔΔG guard display,
B-factor vs pLDDT labelling, ligand pocket view.
"""
import math
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import protein_core as pc
from helpers import MMCIF_HEADER, cif_row, pdb_atom

APP = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                   "app.py")
SEQ36 = "ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQRS"
AA3 = {v: k for k, v in pc.AA3.items() if len(k) == 3}


def helix_xyz(i):
    ang = math.radians(100 * i)
    return (6.0 * math.cos(ang), 6.0 * math.sin(ang), 1.5 * i)


def helix_pdb(seq=SEQ36, chain="A", b=88.0):
    lines = []
    for i, aa in enumerate(seq):
        cx, cy, cz = helix_xyz(i)
        for atom, (dx, dy, dz), el in (
                ("N", (-1.2, 0, -0.5), "N"), ("CA", (0, 0, 0), "C"),
                ("C", (1.2, 0, 0.5), "C"), ("O", (1.8, 0.8, 0.5), "O"),
                ("CB", (0, 1.5, 0), "C")):
            lines.append(pdb_atom(atom=atom, resname=AA3[aa], chain=chain,
                                  resnum=i + 1, xyz=(cx + dx, cy + dy, cz + dz),
                                  b=b, element=el))
    return "\n".join(lines) + "\nEND\n"


def helix_cif_with_ligand(seq=SEQ36):
    rows = []
    for i, aa in enumerate(seq):
        cx, cy, cz = helix_xyz(i)
        for atom, (dx, dy, dz), el in (
                ("N", (-1.2, 0, -0.5), "N"), ("CA", (0, 0, 0), "C"),
                ("C", (1.2, 0, 0.5), "C"), ("O", (1.8, 0.8, 0.5), "O")):
            rows.append(cif_row(atom=atom, comp=AA3[aa], label_seq=i + 1,
                                xyz=(cx + dx, cy + dy, cz + dz), b=22.0,
                                element=el))
    # HEM ligand near residue 10's CA, plus waters (excluded from pocket)
    lx, ly, lz = helix_xyz(9)
    for k, (atom, el) in enumerate((("FE", "FE"), ("NA", "N"), ("C1A", "C"))):
        rows.append(cif_row(group="HETATM", atom=atom, comp="HEM",
                            label_seq=".", xyz=(lx + 2 + k, ly, lz), b=20.0,
                            auth_seq=101, element=el))
    rows.append(cif_row(group="HETATM", atom="O", comp="HOH", label_seq=".",
                        xyz=(0, 0, 0), auth_seq=201, element="O"))
    return MMCIF_HEADER + "\n".join(rows) + "\n#\n"


def af_record(accession="P12345"):
    structure = pc.parse_pdb_record(
        helix_pdb(), source_hint="alphafold",
        provenance=pc.Provenance(source="AlphaFold DB", source_id=accession,
                                 evidence=pc.EvidenceCategory.EXTERNAL))
    return pc.ProteinRecord(
        accession=accession, name="Mock lysozyme-like protein",
        gene="MOCK1", organism="Testus mockus", sequence=SEQ36,
        structure=structure, warnings=list(structure.warnings),
        provenance=pc.Provenance(source="AlphaFold DB", source_id=accession,
                                 evidence=pc.EvidenceCategory.EXTERNAL))


def rcsb_record():
    return pc.parse_mmcif_record(
        helix_cif_with_ligand(), source_hint="experimental",
        provenance=pc.Provenance(source="RCSB PDB", source_id="1TST",
                                 method="experimental structure",
                                 evidence=pc.EvidenceCategory.EXTERNAL))


CANDIDATES = [
    pc.ProteinRecord(accession="P11111", name="Insulin", gene="INS",
                     organism="Mus musculus", sequence=SEQ36, length=36,
                     reviewed=True),
    pc.ProteinRecord(accession="P12345", name="Insulin", gene="INS",
                     organism="Homo sapiens", sequence=SEQ36, length=36,
                     reviewed=True),
]


class AppIntegrationTest(unittest.TestCase):
    def setUp(self):
        self.calls = []
        def search(**kwargs):
            self.calls.append(("search", kwargs))
            return list(CANDIDATES)
        def fetch_af(accession):
            self.calls.append(("alphafold", accession))
            return af_record(accession)
        def fetch_rcsb(pdb_id, fmt="mmcif"):
            self.calls.append(("rcsb", pdb_id))
            return rcsb_record()
        def fetch_uni(accession):
            self.calls.append(("uniprot", accession))
            return pc.ProteinRecord(
                accession=accession.upper(), name="Mock lysozyme-like protein",
                gene="MOCK1", organism="Testus mockus", sequence=SEQ36,
                reviewed=True,
                provenance=pc.Provenance(
                    source="UniProt", source_id=accession.upper(),
                    evidence=pc.EvidenceCategory.EXTERNAL))
        self._patchers = [
            mock.patch.object(pc, "search_uniprot_candidates", search),
            mock.patch.object(pc, "fetch_alphafold_protein", fetch_af),
            mock.patch.object(pc, "fetch_rcsb_structure", fetch_rcsb),
            mock.patch.object(pc, "fetch_uniprot_accession", fetch_uni),
        ]
        for p in self._patchers:
            p.start()

    def tearDown(self):
        for p in self._patchers:
            p.stop()

    # -- helpers ---------------------------------------------------------
    def run_app(self):
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(APP, default_timeout=120).run()
        self.assert_no_exception(at)
        return at

    def assert_no_exception(self, at):
        self.assertEqual([str(e.value) for e in at.exception], [],
                         "AppTest exceptions")

    @staticmethod
    def all_text(at):
        parts = []
        for group in (at.markdown, at.caption, at.header, at.subheader,
                      at.info, at.warning, at.error, at.text):
            parts += [str(el.value) for el in group]
        parts += [f"{m.label} {m.value}" for m in at.metric]
        return "\n".join(parts)

    @staticmethod
    def by_label(elements, label):
        for el in elements:
            if el.label == label:
                return el
        raise AssertionError(
            f"no element labelled {label!r}; have {[e.label for e in elements]}")

    def switch_mode(self, at, mode_label):
        self.by_label(at.radio, "Protein source").set_value(mode_label).run()
        self.assert_no_exception(at)
        return at

    # -- tests -----------------------------------------------------------
    def test_default_library_render_zero_exceptions(self):
        at = self.run_app()
        text = self.all_text(at)
        self.assertIn("probs_source=proteinmpnn", text)
        self.assertIn("AlphaFold pLDDT", text)
        self.assertIn("Library assets are precomputed", text)

    def test_each_input_mode_renders(self):
        at = self.run_app()
        expectations = [
            ("🔎 Search UniProt (name / gene / organism)",
             ["Protein name (e.g. insulin, lactoferrin)",
              "Gene (e.g. INS, TP53)", "Organism (e.g. Homo sapiens)"]),
            ("🆔 Direct ID (UniProt / PDB / AlphaFold)",
             ["UniProt accession (e.g. P01308)", "PDB ID (e.g. 1LYZ)",
              "AlphaFold / UniProt accession (e.g. P00698)"]),
            ("⬆️ Upload structure or FASTA", []),
            ("✏️ Paste sequence / FASTA", ["Sequence or FASTA"]),
            ("📚 Library (curated proteins)", []),
        ]
        for mode, labels in expectations:
            self.switch_mode(at, mode)
            have = [e.label for e in at.text_input] + \
                   [e.label for e in at.text_area]
            for label in labels:
                self.assertIn(label, have, f"{mode}: missing {label}")
            if mode.startswith("⬆️"):
                self.assertEqual(len(at.file_uploader), 1)
                self.assertIn(".cif", at.file_uploader[0].label)
                self.assertIn(".fasta", at.file_uploader[0].label)

    def test_search_disambiguation_never_auto_chooses(self):
        at = self.run_app()
        self.switch_mode(at, "🔎 Search UniProt (name / gene / organism)")
        self.by_label(at.text_input,
                      "Protein name (e.g. insulin, lactoferrin)").set_value("insulin")
        self.by_label(at.text_input, "Gene (e.g. INS, TP53)").set_value("INS")
        self.by_label(at.text_input,
                      "Organism (e.g. Homo sapiens)").set_value("Homo sapiens")
        self.by_label(at.button, "Search UniProt").click().run()
        self.assert_no_exception(at)
        self.assertEqual(self.calls[0][0], "search")
        self.assertEqual(self.calls[0][1]["name"], "insulin")
        self.assertEqual(self.calls[0][1]["gene"], "INS")
        self.assertEqual(self.calls[0][1]["organism"], "Homo sapiens")
        # No candidate chosen yet -> no AlphaFold fetch happened, button off
        self.assertNotIn("alphafold", [c[0] for c in self.calls])
        fetch_btn = self.by_label(
            at.button, "Fetch AlphaFold structure for chosen candidate")
        self.assertTrue(fetch_btn.disabled)
        choice = [s for s in at.selectbox
                  if s.label.startswith("UniProt candidates")][0]
        self.assertIsNone(choice.value)
        human = [o for o in choice.options if "P12345" in o][0]
        choice.set_value(human).run()
        self.assert_no_exception(at)
        self.by_label(at.button,
                      "Fetch AlphaFold structure for chosen candidate").click().run()
        self.assert_no_exception(at)
        self.assertIn(("alphafold", "P12345"), self.calls)
        self.assertNotIn(("alphafold", "P11111"), self.calls)
        text = self.all_text(at)
        self.assertIn("Mock lysozyme-like protein", text)
        self.assertIn("probs_source=own_gnn", text)
        self.assertIn("ΔΔG unavailable", text)
        self.assertIn("AlphaFold pLDDT", text)

    def test_direct_pdb_id_bfactor_and_ligand_pocket(self):
        at = self.run_app()
        self.switch_mode(at, "🆔 Direct ID (UniProt / PDB / AlphaFold)")
        self.by_label(at.text_input, "PDB ID (e.g. 1LYZ)").set_value("1TST")
        self.by_label(at.button, "Fetch RCSB structure").click().run()
        self.assert_no_exception(at)
        self.assertIn(("rcsb", "1TST"), self.calls)
        text = self.all_text(at)
        self.assertIn("B-factor (experimental)", text)
        self.assertIn("probs_source=own_gnn", text)
        self.assertIn("HEM", text)  # ligand preserved in quality report
        self.by_label(at.radio, "Representation").set_value(
            "Ligand / pocket").run()
        self.assert_no_exception(at)
        self.assertIn("pocket residues", self.all_text(at))

    def test_direct_uniprot_record_then_alphafold_offer(self):
        at = self.run_app()
        self.switch_mode(at, "🆔 Direct ID (UniProt / PDB / AlphaFold)")
        self.by_label(at.text_input,
                      "UniProt accession (e.g. P01308)").set_value("P12345")
        self.by_label(at.button, "Fetch UniProt record").click().run()
        self.assert_no_exception(at)
        text = self.all_text(at)
        self.assertIn("Sequence record", text)
        self.assertIn("36 aa", text)
        self.by_label(at.button,
                      "Fetch AlphaFold structure for P12345").click().run()
        self.assert_no_exception(at)
        self.assertIn("probs_source=own_gnn", self.all_text(at))

    def test_direct_alphafold_accession(self):
        at = self.run_app()
        self.switch_mode(at, "🆔 Direct ID (UniProt / PDB / AlphaFold)")
        self.by_label(at.text_input,
                      "AlphaFold / UniProt accession (e.g. P00698)").set_value("P12345")
        self.by_label(at.button, "Fetch AlphaFold structure").click().run()
        self.assert_no_exception(at)
        text = self.all_text(at)
        self.assertIn("AlphaFold pLDDT", text)
        self.assertIn("probs_source=own_gnn", text)

    def test_upload_mmcif_structure_with_ligand(self):
        at = self.run_app()
        self.switch_mode(at, "⬆️ Upload structure or FASTA")
        at.file_uploader[0].set_value(
            ("mock.cif", helix_cif_with_ligand().encode(),
             "chemical/x-mmcif")).run()
        self.assert_no_exception(at)
        text = self.all_text(at)
        self.assertIn("probs_source=own_gnn", text)
        self.assertIn("HEM", text)
        # uploaded file of unknown origin: not labelled pLDDT
        self.assertIn("source unknown", text)

    def test_upload_fasta_with_accession_offers_alphafold(self):
        at = self.run_app()
        self.switch_mode(at, "⬆️ Upload structure or FASTA")
        fasta = f">sp|P12345|MOCK_TEST Mock protein OS=Testus mockus GN=MOCK1\n{SEQ36}\n"
        at.file_uploader[0].set_value(
            ("mock.fasta", fasta.encode(), "text/plain")).run()
        self.assert_no_exception(at)
        self.assertIn("Sequence record", self.all_text(at))
        self.by_label(at.button,
                      "Fetch AlphaFold structure for P12345").click().run()
        self.assert_no_exception(at)
        self.assertIn("probs_source=own_gnn", self.all_text(at))

    def test_upload_invalid_file_graceful_error(self):
        at = self.run_app()
        self.switch_mode(at, "⬆️ Upload structure or FASTA")
        at.file_uploader[0].set_value(
            ("junk.txt", b"this is not a protein file at all!!! 12345",
             "text/plain")).run()
        self.assert_no_exception(at)
        self.assertIn("could not be used", self.all_text(at))

    def test_paste_arbitrary_sequence_no_fake_structure(self):
        at = self.run_app()
        self.switch_mode(at, "✏️ Paste sequence / FASTA")
        self.by_label(at.text_area, "Sequence or FASTA").set_value(SEQ36)
        self.by_label(at.button, "Validate sequence").click().run()
        self.assert_no_exception(at)
        text = self.all_text(at)
        self.assertIn("Sequence record", text)
        self.assertIn("does **not**", text)
        self.assertIn("predict structures for arbitrary sequences", text)
        self.assertNotIn("Fetch AlphaFold structure for",
                         [b.label for b in at.button])

    def test_paste_fasta_accession_then_fetch(self):
        at = self.run_app()
        self.switch_mode(at, "✏️ Paste sequence / FASTA")
        self.by_label(at.text_area, "Sequence or FASTA").set_value(
            f">sp|P12345|MOCK_TEST Mock protein\n{SEQ36}\n")
        self.by_label(at.button, "Validate sequence").click().run()
        self.assert_no_exception(at)
        self.by_label(at.button,
                      "Fetch AlphaFold structure for P12345").click().run()
        self.assert_no_exception(at)
        self.assertIn("probs_source=own_gnn", self.all_text(at))

    def test_representations_and_colour_modes_render(self):
        # Viz features (dissection edges, representations, colouring,
        # sequence viewer) must keep working on an own-GNN protein.
        at = self.run_app()
        self.switch_mode(at, "🆔 Direct ID (UniProt / PDB / AlphaFold)")
        self.by_label(at.text_input, "PDB ID (e.g. 1LYZ)").set_value("1TST")
        self.by_label(at.button, "Fetch RCSB structure").click().run()
        self.assert_no_exception(at)
        reps = self.by_label(at.radio, "Representation").options
        self.assertEqual(len(reps), 7)
        for rep in reps:
            self.by_label(at.radio, "Representation").set_value(rep).run()
            self.assert_no_exception(at)
        modes = self.by_label(at.selectbox, "Colour by").options
        self.assertTrue(any("B-factor" in m for m in modes))
        self.assertFalse(any("pLDDT" in m and "not pLDDT" not in m
                             for m in modes))
        for mode in modes:
            self.by_label(at.selectbox, "Colour by").set_value(mode).run()
            self.assert_no_exception(at)

    def test_upload_format_variants(self):
        at = self.run_app()
        self.switch_mode(at, "⬆️ Upload structure or FASTA")
        # .pdb structure
        at.file_uploader[0].set_value(
            ("mock.pdb", helix_pdb().encode(), "chemical/x-pdb")).run()
        self.assert_no_exception(at)
        self.assertIn("probs_source=own_gnn", self.all_text(at))
        # .fa sequence (arbitrary header -> no fake structure)
        at.file_uploader[0].set_value(
            ("mock.fa", f">my_protein\n{SEQ36}\n".encode(),
             "text/plain")).run()
        self.assert_no_exception(at)
        text = self.all_text(at)
        self.assertIn("Sequence record", text)
        self.assertIn("predict structures for arbitrary sequences", text)
        # .txt raw sequence
        at.file_uploader[0].set_value(
            ("seq.txt", SEQ36.encode(), "text/plain")).run()
        self.assert_no_exception(at)
        self.assertIn("Sequence record", self.all_text(at))

    def test_upload_multichain_and_range(self):
        at = self.run_app()
        self.switch_mode(at, "⬆️ Upload structure or FASTA")
        two_chain = helix_pdb(chain="A").replace("\nEND\n", "\n") + \
            helix_pdb(chain="B", b=40.0)
        at.file_uploader[0].set_value(
            ("two.pdb", two_chain.encode(), "chemical/x-pdb")).run()
        self.assert_no_exception(at)
        chain_box = self.by_label(at.selectbox, "Chain")
        self.assertEqual(chain_box.options, ["A", "B"])
        chain_box.set_value("B").run()
        self.assert_no_exception(at)
        self.assertIn("Chain loaded:** B of A, B", self.all_text(at))
        self.by_label(at.number_input,
                      "Residue range start (0 = full)").set_value(5).run()
        self.assert_no_exception(at)
        self.assertIn("32 aa", self.all_text(at))

    def test_paste_invalid_sequence_graceful_error(self):
        at = self.run_app()
        self.switch_mode(at, "✏️ Paste sequence / FASTA")
        self.by_label(at.text_area, "Sequence or FASTA").set_value(
            "ACDE12345!!!")
        self.by_label(at.button, "Validate sequence").click().run()
        self.assert_no_exception(at)
        self.assertIn("could not be used", self.all_text(at))


if __name__ == "__main__":
    unittest.main()
