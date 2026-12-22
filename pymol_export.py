"""PyMOL / PyMOLish Studio companion export (original code).

Generates a plain-text PyMOL command script (.pml) that opens the structure
the user is viewing in the lab, coloured by the lab's burial classes
(core / middle / surface neighbour counts), for publication figures.

This is a companion/figure export only: PyMOLish Studio
(https://github.com/adrian-jasinski/pymolish-studio, a desktop fork of
open-source PyMOL by Adrian Jasinski) inspired it, but no code from that
project is used or embedded here, and this module adds no viewer to the lab.
The .pml format is just PyMOL's own command-script format.
"""
import os
import re

# Same burial colours as app.py (CORE / MID / SURF).
CORE_HEX, MID_HEX, SURF_HEX = "#2456d6", "#0aa6a6", "#f5820b"
CORE_MIN_NEIGHBOURS = 18   # core:   neigh >= 18
SURFACE_MAX_NEIGHBOURS = 12  # surface: neigh < 12; middle in between

_AA3 = dict(zip("ACDEFGHIKLMNPQRSTVWY",
                "ALA CYS ASP GLU PHE GLY HIS ILE LYS LEU MET ASN PRO GLN "
                "ARG SER THR VAL TRP TYR".split()))


def _hex_to_rgb(hex_colour):
    h = hex_colour.lstrip("#")
    return tuple(round(int(h[i:i + 2], 16) / 255, 3) for i in (0, 2, 4))


def _clean_comment(text):
    """One safe comment line: no newlines/control chars (script injection)."""
    text = re.sub(r"[\x00-\x1f\x7f]+", " ", str(text or ""))
    return re.sub(r"\s+", " ", text).strip()[:200]


def _clean_filename(filename, fallback):
    """Basename only, no quotes/semicolons/newlines that could break the
    PyMOL ``load`` command or inject extra commands into the script."""
    name = os.path.basename(str(filename or "").strip())
    name = re.sub(r"[\x00-\x1f\x7f\"';]+", "", name).strip()
    return name or fallback


def compress_residue_ranges(residue_numbers):
    """[1,2,3,5,7,8] -> '1-3+5+7-8' (PyMOL ``resi`` syntax).

    Order is preserved as given (duplicates dropped); only runs of
    consecutive non-negative numbers are compressed, so non-consecutive
    or negative numbering stays explicit and unambiguous.
    """
    seen, nums = set(), []
    for n in residue_numbers:
        n = int(n)
        if n not in seen:
            seen.add(n)
            nums.append(n)
    parts, i = [], 0
    while i < len(nums):
        j = i
        if nums[i] >= 0:
            while (j + 1 < len(nums) and nums[j + 1] == nums[j] + 1):
                j += 1
        parts.append(f"{nums[i]}-{nums[j]}" if j > i else str(nums[i]))
        i = j + 1
    return "+".join(parts)


def build_pml(accession, name, seq, residue_numbers, neighbour_counts,
              structure_filename=None, selected_index=None):
    """Return a .pml script string for one protein record.

    ``residue_numbers`` are the structure's own residue numbers (app P['nums'])
    and ``neighbour_counts`` the per-residue burial counts (P['neigh']);
    ``selected_index`` is a 0-based index into the sequence, or None.
    """
    seq = str(seq or "")
    nums = [int(n) for n in residue_numbers]
    neigh = [float(n) for n in neighbour_counts]
    if not (len(seq) == len(nums) == len(neigh)):
        raise ValueError(
            f"seq/residue_numbers/neighbour_counts length mismatch: "
            f"{len(seq)}/{len(nums)}/{len(neigh)}")
    if selected_index is not None and not 0 <= int(selected_index) < len(seq):
        raise ValueError(f"selected_index {selected_index} out of range "
                         f"for sequence length {len(seq)}")

    acc = _clean_comment(accession) or "protein"
    safe_acc = re.sub(r"[^A-Za-z0-9_.-]+", "_", acc) or "protein"
    filename = _clean_filename(structure_filename, f"{safe_acc}.pdb")
    title = _clean_comment(f"{name} ({accession})") if name else acc

    groups = [
        ("core_residues", "burial_core", CORE_HEX,
         [n for n, c in zip(nums, neigh) if c >= CORE_MIN_NEIGHBOURS],
         f"core, >= {CORE_MIN_NEIGHBOURS} neighbours"),
        ("mid_residues", "burial_mid", MID_HEX,
         [n for n, c in zip(nums, neigh)
          if SURFACE_MAX_NEIGHBOURS <= c < CORE_MIN_NEIGHBOURS],
         f"middle, {SURFACE_MAX_NEIGHBOURS}-{CORE_MIN_NEIGHBOURS - 1} neighbours"),
        ("surface_residues", "burial_surface", SURF_HEX,
         [n for n, c in zip(nums, neigh) if c < SURFACE_MAX_NEIGHBOURS],
         f"surface, < {SURFACE_MAX_NEIGHBOURS} neighbours"),
    ]

    lines = [
        "# Protein Inverse-Folding Lab — PyMOL / PyMOLish Studio companion script",
        f"# Protein: {title}",
        "# Burial colouring matches the lab: blue = core, teal = middle,",
        "# orange = surface (neighbour counts within 10 A of each Calpha).",
        "#",
        "# How to use:",
        f"#   1. Put the downloaded structure file ({filename}) in the same",
        "#      folder as this .pml file. (Library proteins: load the same",
        "#      accession via Direct ID in the lab and download its structure.)",
        "#   2. Run:  pymol <this-file>.pml",
        "#      or open this file in PyMOLish Studio",
        "#      (https://github.com/adrian-jasinski/pymolish-studio).",
        "#      Browser demo: https://adrian-jasinski.github.io/pymolish-wasm/",
        "#   3. For a figure:  ray 2400, 1800   then   png figure.png",
        "",
        f"load {filename}",
        "hide everything",
        "show cartoon",
        "show surface",
        "set transparency, 0.35",
        "set cartoon_fancy_helices, 1",
        "",
    ]
    for _sel, colour_name, hex_colour, _res, _desc in groups:
        r, g, b = _hex_to_rgb(hex_colour)
        lines.append(f"set_color {colour_name}, [{r}, {g}, {b}]  # {hex_colour}")
    lines.append("")
    for sel, colour_name, _hex, residues, desc in groups:
        if not residues:
            lines.append(f"# {sel}: none in this protein ({desc})")
            continue
        lines.append(f"select {sel}, resi {compress_residue_ranges(residues)}"
                     f"  # {desc}, {len(residues)} residues")
        lines.append(f"color {colour_name}, {sel}")
    if selected_index is not None:
        i = int(selected_index)
        label = f"{_AA3.get(seq[i].upper(), seq[i].upper())}{nums[i]}"
        lines += [
            "",
            f"# Selected residue in the lab: {label} (sequence position {i + 1})",
            f"select selected_residue, resi {nums[i]}",
            "show sticks, selected_residue",
            "color red, selected_residue",
            f'label selected_residue and name CA, "{label}"',
            "set label_size, 20",
        ]
    lines += [
        "",
        "bg_color white",
        "set antialias, 2",
        "set ray_shadows, 1",
        "zoom all",
        "",
    ]
    return "\n".join(lines)
