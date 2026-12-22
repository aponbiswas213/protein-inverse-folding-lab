"""PyMOL/PyMOLish companion .pml export tests."""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pymol_export import build_pml, compress_residue_ranges  # noqa: E402


class TestRangeCompression(unittest.TestCase):
    def test_consecutive_and_gaps(self):
        self.assertEqual(compress_residue_ranges([1, 2, 3, 5, 7, 8]),
                         "1-3+5+7-8")

    def test_single_and_empty(self):
        self.assertEqual(compress_residue_ranges([42]), "42")
        self.assertEqual(compress_residue_ranges([]), "")

    def test_non_consecutive_and_duplicates(self):
        self.assertEqual(compress_residue_ranges([10, 12, 12, 20]),
                         "10+12+20")

    def test_negative_numbers_stay_explicit(self):
        self.assertEqual(compress_residue_ranges([-2, -1, 1, 2]),
                         "-2+-1+1-2")


class TestBuildPml(unittest.TestCase):
    # nums offset from 1 and non-consecutive; neigh: core/mid/surface mix
    SEQ = "ACDEFG"
    NUMS = [5, 6, 7, 9, 10, 20]
    NEIGH = [20, 18, 15, 12, 11, 3]  # core:5,6  mid:7,9  surface:10,20

    def build(self, **kw):
        return build_pml("P00000", "Test protein", self.SEQ, self.NUMS,
                         self.NEIGH, **kw)

    def test_header_and_default_load_line(self):
        pml = self.build()
        self.assertIn("# Protein: Test protein (P00000)", pml)
        self.assertIn("pymolish-wasm", pml)
        self.assertIn("\nload P00000.pdb\n", pml)
        self.assertIn("hide everything", pml)
        self.assertIn("show cartoon", pml)
        self.assertIn("show surface", pml)
        self.assertIn("bg_color white", pml)
        self.assertIn("set antialias, 2", pml)
        self.assertIn("set ray_shadows, 1", pml)
        self.assertTrue(pml.rstrip().endswith("zoom all"))

    def test_custom_structure_filename_basename_only(self):
        pml = self.build(structure_filename="/tmp/evil/../my file.cif")
        self.assertIn("\nload my file.cif\n", pml)

    def test_colours_and_selections(self):
        pml = self.build()
        # app colours CORE #2456d6 / MID #0aa6a6 / SURF #f5820b as rgb
        self.assertIn("set_color burial_core, [0.141, 0.337, 0.839]", pml)
        self.assertIn("set_color burial_mid, [0.039, 0.651, 0.651]", pml)
        self.assertIn("set_color burial_surface, [0.961, 0.51, 0.043]", pml)
        self.assertIn("select core_residues, resi 5-6", pml)
        self.assertIn("select mid_residues, resi 7+9", pml)
        self.assertIn("select surface_residues, resi 10+20", pml)
        self.assertIn("color burial_core, core_residues", pml)
        self.assertIn("color burial_mid, mid_residues", pml)
        self.assertIn("color burial_surface, surface_residues", pml)

    def test_empty_group_omitted(self):
        pml = build_pml("P1", "All core", "ACD", [1, 2, 3], [30, 25, 19])
        self.assertIn("select core_residues, resi 1-3", pml)
        self.assertNotIn("select mid_residues", pml)
        self.assertNotIn("select surface_residues", pml)
        self.assertIn("# mid_residues: none", pml)

    def test_single_residue(self):
        pml = build_pml("P2", "One", "E", [53], [20])
        self.assertIn("select core_residues, resi 53", pml)

    def test_selected_highlight(self):
        pml = self.build(selected_index=3)  # E, residue number 9
        self.assertIn("select selected_residue, resi 9", pml)
        self.assertIn("show sticks, selected_residue", pml)
        self.assertIn("color red, selected_residue", pml)
        self.assertIn('label selected_residue and name CA, "GLU9"', pml)

    def test_no_selected_by_default(self):
        self.assertNotIn("selected_residue", self.build())

    def test_newline_injection_sanitized(self):
        pml = build_pml("P3\ndelete all", "Evil\nload /etc/passwd\r\nquit",
                        "AC", [1, 2], [20, 5],
                        structure_filename="x.pdb\ndelete all")
        for line in pml.splitlines():
            self.assertFalse(line.startswith("delete all"), line)
            self.assertFalse(line.startswith("load /etc"), line)
            self.assertFalse(line.startswith("quit"), line)
        self.assertIn("load x.pdbdelete all", pml)  # newline stripped, one line

    def test_length_mismatch_and_bad_index_raise(self):
        with self.assertRaises(ValueError):
            build_pml("P4", "Bad", "ACD", [1, 2], [20, 20, 20])
        with self.assertRaises(ValueError):
            self.build(selected_index=6)


if __name__ == "__main__":
    unittest.main()
