"""Generalized, defensive input core for the protein platform.

Parsers (PDB/.ent, mmCIF/.cif, FASTA/.fa/.faa, raw sequence), file
validation, retrieval helpers (UniProt search/fetch, RCSB PDB, AlphaFold),
structural quality reporting, and the L3 ΔΔG feature-source guard.

Design rules:
- Nothing is silently dropped: extra models, altlocs, ligands/metals/waters,
  non-standard residues, missing atoms and numbering gaps all surface as
  warnings or explicit info lists on the returned records (see records.py).
- The B-factor column is labelled by source: pLDDT only for AlphaFold,
  B-factor for experimental structures, "unknown" otherwise.
- Network access goes through an injectable ``fetcher(url) -> bytes|str``
  callable so tests run entirely on fixtures/mocks.
- mmCIF support is a minimal stdlib ``atom_site`` loop parser (no gemmi /
  Biopython dependency, to keep the Streamlit Cloud footprint unchanged).
  It reads auth_* numbering preferentially (matching PDB numbering),
  falls back to label_*, handles quoted values and ``;`` text fields, and
  ignores other categories. It does not expand symmetry, assemblies, or
  entity sequences.
"""
from __future__ import annotations

import json
import math
import os
import re
import urllib.error
import urllib.parse
import urllib.request
from typing import Callable, Optional

from records import (
    ChainRecord, EvidenceCategory, LigandInfo, LogOddsSource, PredictionRecord,
    ProteinRecord, Provenance, ResidueRecord, StructureRecord, TaggedLogOdds,
    normalize_log_odds_source, structural_quality_report,
)

__all__ = [
    "InputValidationError", "FileTooLargeError", "UnsupportedFormatError",
    "CorruptInputError", "RetrievalError",
    "MAX_UPLOAD_BYTES", "validate_upload", "sniff_format", "ValidatedInput",
    "parse_pdb_record", "parse_mmcif_record", "parse_structure_text",
    "parse_structure_bytes", "parse_fasta", "parse_raw_sequence",
    "parse_sequence_input", "validate_sequence", "load_input_bytes",
    "structural_quality_report",
    "build_uniprot_search_query", "parse_uniprot_search_json",
    "parse_uniprot_entry_json", "search_uniprot_candidates",
    "fetch_uniprot_accession", "fetch_rcsb_structure",
    "fetch_alphafold_structure", "fetch_alphafold_protein",
    "validate_uniprot_accession", "validate_pdb_id",
    "predict_ddg_checked", "additive_ddg_checked", "log_odds_from_probs",
    "AA", "AMBIGUOUS_AA",
]

AA = "ACDEFGHIKLMNPQRSTVWY"
AMBIGUOUS_AA = {  # allowed in sequences, always flagged
    "X": "unknown amino acid",
    "B": "aspartate/asparagine (D/N)",
    "Z": "glutamate/glutamine (E/Q)",
    "J": "leucine/isoleucine (I/L)",
    "U": "selenocysteine",
    "O": "pyrrolysine",
}
# Three-letter -> one-letter. Standard 20 plus common modified residues,
# which are mapped to their parent amino acid but flagged non-standard.
AA3_STANDARD = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q',
    'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K',
    'MET': 'M', 'PHE': 'F', 'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W',
    'TYR': 'Y', 'VAL': 'V',
}
AA3_MODIFIED = {  # mapped, but flagged: the chemistry is not the parent AA
    'MSE': 'M',   # selenomethionine (usually HETATM)
    'SEC': 'C',   # selenocysteine; legacy mapping to Cys kept, flagged
    'PYL': 'K',   # pyrrolysine; legacy mapping to Lys kept, flagged
    'HYP': 'P', 'PTR': 'Y', 'SEP': 'S', 'TPO': 'T', 'CSO': 'C', 'KCX': 'K',
    'MLY': 'K', 'ALY': 'K', 'HIC': 'H', 'CAS': 'C', 'OCS': 'C', 'CME': 'C',
    'ASX': 'X', 'GLX': 'X', 'UNK': 'X', 'XAA': 'X',
}
MAX_UPLOAD_BYTES = 25 * 1024 * 1024      # 25 MiB
MAX_SEQUENCE_LENGTH = 20_000
HERE = os.path.dirname(os.path.abspath(__file__))


class InputValidationError(ValueError):
    """Base class so the UI can catch one type for all bad input."""


class FileTooLargeError(InputValidationError):
    pass


class UnsupportedFormatError(InputValidationError):
    pass


class CorruptInputError(InputValidationError):
    pass


class RetrievalError(InputValidationError):
    pass


# --------------------------------------------------------------------------
# File validation / format sniffing
# --------------------------------------------------------------------------

_EXTENSION_FORMATS = {
    ".pdb": "pdb", ".ent": "pdb",
    ".cif": "mmcif", ".mmcif": "mmcif",
    ".fa": "fasta", ".faa": "fasta", ".fasta": "fasta", ".fas": "fasta",
}


class ValidatedInput:
    """Result of validate_upload: decoded text + sniffed format + warnings."""

    def __init__(self, text, fmt, warnings, filename=""):
        self.text = text
        self.format = fmt
        self.warnings = warnings
        self.filename = filename

    def __repr__(self):
        return (f"ValidatedInput(format={self.format!r}, "
                f"chars={len(self.text)}, warnings={self.warnings!r})")


def sniff_format(text: str) -> str:
    """Identify pdb / mmcif / fasta / raw_sequence / unknown from content."""
    head = text[:200_000]
    if "_atom_site." in head or re.search(r"(?m)^data_\S+\s*$", head):
        return "mmcif"
    lines = [ln for ln in head.splitlines() if ln.strip()][:200]
    if any(ln.startswith(("ATOM  ", "HETATM", "HEADER", "MODEL ", "SEQRES"))
           for ln in lines):
        return "pdb"
    stripped = text.lstrip()
    if stripped.startswith(">"):
        return "fasta"
    compact = re.sub(r"\s+", "", text).upper()
    if compact and len(compact) <= MAX_SEQUENCE_LENGTH and re.fullmatch(
            r"[A-Z\*\-]+", compact) and sum(
                c in AA + "".join(AMBIGUOUS_AA) for c in compact) >= 0.9 * len(compact):
        return "raw_sequence"
    return "unknown"


def validate_upload(data, filename: str = "",
                    max_bytes: int = MAX_UPLOAD_BYTES) -> ValidatedInput:
    """Size-limit, decode, sniff, and cross-check extension vs content.

    Content wins over extension (with a warning) because users rename files;
    binary/corrupt content raises CorruptInputError with a usable message.
    """
    if isinstance(data, str):
        raw = data.encode("utf-8", "replace")
        text = data
    else:
        raw = bytes(data)
        if b"\x00" in raw[:8192]:
            raise CorruptInputError(
                "File looks binary (contains NUL bytes), not PDB/mmCIF/FASTA text. "
                "Upload the uncompressed text file.")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError:
            try:
                text = raw.decode("latin-1")
            except Exception as exc:  # pragma: no cover - latin-1 cannot fail
                raise CorruptInputError(f"Could not decode file as text: {exc}")
    if len(raw) > max_bytes:
        raise FileTooLargeError(
            f"File is {len(raw) / 1e6:.1f} MB; limit is {max_bytes / 1e6:.0f} MB. "
            "Upload a single chain/model or a residue range instead.")
    if not text.strip():
        raise CorruptInputError("File is empty.")
    warnings = []
    fmt = sniff_format(text)
    ext = os.path.splitext(filename or "")[1].lower()
    ext_fmt = _EXTENSION_FORMATS.get(ext)
    if fmt == "unknown" and ext_fmt:
        fmt = ext_fmt
        warnings.append(
            f"Content did not sniff as {ext_fmt}; trusting the {ext} extension "
            "and letting the parser judge.")
    elif ext_fmt and fmt != ext_fmt:
        warnings.append(
            f"Extension {ext} suggests {ext_fmt} but content looks like {fmt}; "
            f"parsing as {fmt}.")
    elif ext and ext not in _EXTENSION_FORMATS and ext != ".txt":
        warnings.append(f"Unrecognised extension {ext}; parsing by content ({fmt}).")
    if fmt == "unknown":
        raise UnsupportedFormatError(
            "Could not recognise the input as PDB, mmCIF, FASTA, or a raw "
            "amino-acid sequence. Check the file is uncompressed text in one "
            "of those formats.")
    return ValidatedInput(text, fmt, warnings, filename)


# --------------------------------------------------------------------------
# Shared structure builder (PDB + mmCIF feed the same logic)
# --------------------------------------------------------------------------

class _StructureBuilder:
    def __init__(self, fmt, source_hint=None, provenance=None, title=""):
        self.fmt = fmt
        self.source_hint = (source_hint or "").strip().lower()
        self.provenance = provenance or Provenance(
            source="upload", evidence=EvidenceCategory.EXTERNAL)
        self.title = title
        self.warnings = []
        self._warned = set()
        self.chains = {}          # chain_id -> ChainRecord (insertion ordered)
        self._residues = {}       # (chain, resnum, icode) -> ResidueRecord
        self._atom_candidates = {}  # (reskey, atom) -> (occ, order, xyz, altloc, b)
        self._atom_order = {}     # reskey -> [atom names in first-seen order]
        self._order = 0
        self.ligands = {}         # (resname, chain, resnum, icode) -> LigandInfo
        self.models_seen = 0
        self._in_first_model = True
        self.malformed_lines = 0
        self.altloc_resolved = 0
        self.seqres_counts = {}   # chain -> declared residue count

    def warn_once(self, key, message):
        if key not in self._warned:
            self._warned.add(key)
            self.warnings.append(message)

    def start_model(self):
        self.models_seen += 1
        self._in_first_model = self.models_seen <= 1

    def note_model_number(self, model_num):
        """mmCIF: track distinct model numbers, keep only the first."""
        if model_num is None:
            if self.models_seen == 0:
                self.models_seen = 1
            self._in_first_model = True
            return
        if not hasattr(self, "_first_model_num"):
            self._first_model_num = model_num
            self.models_seen = 1
            self._seen_models = {model_num}
        elif model_num not in self._seen_models:
            self._seen_models.add(model_num)
            self.models_seen = len(self._seen_models)
        self._in_first_model = model_num == self._first_model_num

    def add_atom(self, record_type, chain, resnum, icode, resname, atom,
                 altloc, xyz, occupancy, bfactor, element):
        if not self._in_first_model:
            return
        chain = (chain or "").strip() or "A"
        resname = (resname or "").strip().upper()
        atom = (atom or "").strip().strip('"').strip("'")
        altloc = (altloc or "").strip()
        if altloc in (".", "?"):
            altloc = ""
        icode = (icode or "").strip()
        if icode in (".", "?"):
            icode = ""
        element = (element or "").strip().upper()
        if element == "H" or (not element and atom.startswith("H")):
            return  # hydrogens: not used anywhere downstream
        is_aa = resname in AA3_STANDARD or resname in AA3_MODIFIED
        if record_type == "HETATM" and not is_aa:
            key = (resname, chain, resnum, icode)
            lig = self.ligands.get(key)
            if lig is None:
                lig = LigandInfo(resname=resname, chain=chain,
                                 resnum=resnum, insertion_code=icode)
                self.ligands[key] = lig
            lig.atom_count += 1
            el = element or "".join(c for c in atom if c.isalpha())[:2].upper()
            if el and el not in lig.elements:
                lig.elements.append(el)
            # Keep coordinates so pocket views work for mmCIF/RCSB ligands,
            # not only for PDB HETATM text re-parsed by the UI.
            lig.atoms.append(tuple(xyz))
            lig.atom_el.append(element or el[:1])
            lig.atom_name.append(atom)
            return
        if not is_aa:
            # ATOM record with an unknown residue name: keep as X, flag it.
            self.warn_once(
                f"unknown-res-{resname}",
                f"Non-standard residue {resname} kept as X (unknown); "
                "models trained on the 20 standard amino acids cannot score it.")
        key = (chain, resnum, icode)
        res = self._residues.get(key)
        if res is None:
            aa = AA3_STANDARD.get(resname) or AA3_MODIFIED.get(resname, "X")
            res = ResidueRecord(
                chain=chain, resnum=resnum, insertion_code=icode, aa=aa,
                aa3=resname, is_nonstandard=resname not in AA3_STANDARD)
            self._residues[key] = res
            self.chains.setdefault(chain, ChainRecord(chain_id=chain)).residues.append(res)
            self._atom_order[key] = []
            if res.is_nonstandard and resname in AA3_MODIFIED and res.aa != "X":
                self.warn_once(
                    f"modified-{resname}",
                    f"Modified/non-standard residue {resname} mapped to "
                    f"{res.aa} and flagged; its chemistry differs from {res.aa}.")
            elif res.is_nonstandard and res.aa == "X":
                self.warn_once(
                    f"unknown-res-{resname}",
                    f"Non-standard residue {resname} kept as X (unknown); "
                    "models trained on the 20 standard amino acids cannot score it.")
        elif res.aa3 != resname:
            self.warn_once(
                f"resname-conflict-{key}",
                f"Residue {chain}:{resnum}{icode} appears as both {res.aa3} "
                f"and {resname}; keeping {res.aa3}.")
        if altloc and altloc not in res.altlocs_seen:
            res.altlocs_seen.append(altloc)
        occ = 1.0 if occupancy is None else occupancy
        cand_key = (key, atom)
        self._order += 1
        prev = self._atom_candidates.get(cand_key)
        if prev is None:
            self._atom_candidates[cand_key] = (occ, self._order, xyz, altloc, bfactor)
            self._atom_order[key].append(atom)
        else:
            # Altloc / duplicate: highest occupancy wins, ties keep first.
            self.altloc_resolved += 1
            if occ > prev[0]:
                self._atom_candidates[cand_key] = (occ, prev[1], xyz, altloc, bfactor)

    def finish(self) -> StructureRecord:
        if self.models_seen > 1:
            self.warnings.append(
                f"File contains {self.models_seen} models (e.g. NMR ensemble); "
                "only the first model was used.")
        if self.altloc_resolved:
            self.warnings.append(
                f"{self.altloc_resolved} alternate-location/duplicate atom(s) "
                "resolved by keeping the highest-occupancy conformer "
                "(ties: first listed).")
        if self.malformed_lines:
            self.warnings.append(
                f"{self.malformed_lines} malformed coordinate line(s) skipped.")
        for key, res in self._residues.items():
            for atom in self._atom_order[key]:
                _occ, _ord, xyz, _alt, bfac = self._atom_candidates[(key, atom)]
                res.atoms[atom] = xyz
                if atom == "CA" and bfac is not None:
                    res.confidence = bfac
            if res.confidence is None:
                bs = [self._atom_candidates[(key, a)][4]
                      for a in self._atom_order[key]
                      if self._atom_candidates[(key, a)][4] is not None]
                res.confidence = float(sum(bs) / len(bs)) if bs else None
        chains = list(self.chains.values())
        if not chains or not any(c.ca_residues for c in chains):
            raise CorruptInputError(
                "No protein residues with CA atoms found. The file may be "
                "corrupt, nucleic-acid-only, or in an unexpected format.")
        # Missing backbone / CA warnings (aggregated, with examples).
        missing_ca = [r.label for c in chains for r in c.residues
                      if "CA" not in r.atoms]
        if missing_ca:
            self.warnings.append(
                f"{len(missing_ca)} residue(s) have no CA atom and are excluded "
                f"from sequence/geometry: {', '.join(missing_ca[:8])}"
                + ("…" if len(missing_ca) > 8 else ""))
        missing_bb = [f"{r.label} ({','.join(r.missing_backbone)})"
                      for c in chains for r in c.residues
                      if "CA" in r.atoms and r.missing_backbone]
        if missing_bb:
            self.warnings.append(
                f"{len(missing_bb)} residue(s) missing backbone atoms "
                f"(N/C/O substituted by CA for geometry): "
                f"{', '.join(missing_bb[:8])}" + ("…" if len(missing_bb) > 8 else ""))
        for chain_id, declared in self.seqres_counts.items():
            observed = len(self.chains.get(chain_id, ChainRecord(chain_id)).residues)
            if declared and observed < declared:
                self.warnings.append(
                    f"Chain {chain_id}: SEQRES declares {declared} residues but "
                    f"only {observed} have coordinates "
                    f"({declared - observed} missing/disordered).")
        ligands = list(self.ligands.values())
        non_water = [lig for lig in ligands if lig.kind != "water"]
        if non_water:
            self.warnings.append(
                "HETATM groups preserved as info (not part of the protein "
                "chain): " + ", ".join(
                    f"{lig.resname} ({lig.kind}, chain {lig.chain})"
                    for lig in non_water[:10]))
        # Confidence-source labelling: never call a B-factor pLDDT by default.
        if self.source_hint in ("alphafold", "alphafold_db", "af"):
            confidence_source = "pLDDT"
        elif self.source_hint in ("experimental", "rcsb", "pdb", "xray",
                                  "x-ray", "cryoem", "cryo-em", "nmr"):
            confidence_source = "B-factor"
        elif "alphafold" in (self.title or "").lower():
            confidence_source = "pLDDT"
            self.warnings.append(
                "Header identifies this as an AlphaFold model; B-factor "
                "column interpreted as pLDDT.")
        else:
            confidence_source = "unknown"
            self.warnings.append(
                "B-factor column source unknown: it is pLDDT only if this is "
                "an AlphaFold model, otherwise an experimental B-factor "
                "(higher = more disordered, opposite meaning). "
                "Labelled 'unknown', not assumed to be pLDDT.")
        return StructureRecord(
            chains=chains, ligands=ligands, warnings=self.warnings,
            provenance=self.provenance, format=self.fmt,
            confidence_source=confidence_source,
            models_seen=max(self.models_seen, 1), title=self.title)


# --------------------------------------------------------------------------
# PDB parser
# --------------------------------------------------------------------------

def parse_pdb_record(text: str, source_hint: Optional[str] = None,
                     provenance: Optional[Provenance] = None) -> StructureRecord:
    """Parse PDB/.ent text into a StructureRecord (all chains preserved).

    First model only (with warning), altlocs resolved by occupancy,
    insertion codes preserved, HETATM ligands/metals/waters listed,
    modified residues mapped + flagged, missing atoms warned about.
    """
    title_bits = []
    builder = _StructureBuilder("pdb", source_hint=source_hint,
                                provenance=provenance)
    saw_atom = False
    for raw in text.splitlines():
        line = raw.ljust(80)
        record = line[:6].strip()
        if record == "MODEL":
            builder.start_model()
        elif record in ("HEADER", "TITLE", "COMPND"):
            title_bits.append(line[10:].strip())
        elif record == "SEQRES":
            chain = line[11].strip() or "A"
            try:
                builder.seqres_counts[chain] = int(line[13:17])
            except ValueError:
                pass
        elif record in ("ATOM", "HETATM"):
            saw_atom = True
            try:
                resnum = int(line[22:26])
                xyz = (float(line[30:38]), float(line[38:46]),
                       float(line[46:54]))
            except ValueError:
                builder.malformed_lines += 1
                continue
            def _float(s):
                try:
                    return float(s)
                except ValueError:
                    return None
            builder.add_atom(
                record_type=record, chain=line[21], resnum=resnum,
                icode=line[26], resname=line[17:20], atom=line[12:16],
                altloc=line[16], xyz=xyz, occupancy=_float(line[54:60]),
                bfactor=_float(line[60:66]), element=line[76:78])
    if not saw_atom:
        raise CorruptInputError(
            "No ATOM/HETATM records found; this does not look like a PDB file.")
    builder.title = " ".join(t for t in title_bits if t)[:300]
    return builder.finish()


# --------------------------------------------------------------------------
# mmCIF parser (minimal atom_site loop; see module docstring for limits)
# --------------------------------------------------------------------------

def _cif_tokens(text: str):
    """Yield mmCIF tokens, handling quotes, ';' text fields and comments."""
    lines = text.splitlines()
    i = 0
    while i < len(lines):
        line = lines[i]
        i += 1
        if line.startswith(";"):
            buf = [line[1:]]
            while i < len(lines) and not lines[i].startswith(";"):
                buf.append(lines[i])
                i += 1
            i += 1  # closing ';'
            yield "\n".join(buf)
            continue
        j, n = 0, len(line)
        while j < n:
            c = line[j]
            if c.isspace():
                j += 1
            elif c == "#":
                break
            elif c in "'\"":
                end = line.find(c, j + 1)
                # A quote only closes if followed by whitespace/EOL (CIF rule).
                while end != -1 and end + 1 < n and not line[end + 1].isspace():
                    end = line.find(c, end + 1)
                if end == -1:
                    yield line[j + 1:]
                    j = n
                else:
                    yield line[j + 1:end]
                    j = end + 1
            else:
                end = j
                while end < n and not line[end].isspace():
                    end += 1
                yield line[j:end]
                j = end


def _cif_atom_site_rows(text: str):
    """Return (column_tags, rows) for the atom_site category, or ([], [])."""
    tokens = list(_cif_tokens(text))
    i, n = 0, len(tokens)
    while i < n:
        tok = tokens[i]
        if tok == "loop_":
            i += 1
            tags = []
            while i < n and tokens[i].startswith("_"):
                tags.append(tokens[i])
                i += 1
            values = []
            while i < n and tokens[i] not in ("loop_", "stop_") \
                    and not tokens[i].startswith("_") \
                    and not tokens[i].lower().startswith("data_") \
                    and not tokens[i].lower().startswith("save_"):
                values.append(tokens[i])
                i += 1
            if i < n and tokens[i] == "stop_":
                i += 1
            if tags and all(t.startswith("_atom_site.") for t in tags):
                rows = [values[k:k + len(tags)]
                        for k in range(0, len(values) - len(tags) + 1, len(tags))]
                return tags, rows
        elif tok.startswith("_atom_site."):
            # Non-loop key/value form (single atom): collect the block.
            pairs = {}
            while i + 1 < n and tokens[i].startswith("_atom_site."):
                pairs[tokens[i]] = tokens[i + 1]
                i += 2
            return list(pairs), [list(pairs.values())]
        elif tok.startswith("_"):
            i += 2  # skip tag + value
        else:
            i += 1
    return [], []


def parse_mmcif_record(text: str, source_hint: Optional[str] = None,
                       provenance: Optional[Provenance] = None) -> StructureRecord:
    """Parse mmCIF/.cif text (atom_site category) into a StructureRecord."""
    tags, rows = _cif_atom_site_rows(text)
    if not tags or not rows:
        raise CorruptInputError(
            "No _atom_site data found; this does not look like an mmCIF "
            "structure file (or it uses a category this minimal parser "
            "does not read).")
    col = {tag.split(".", 1)[1]: idx for idx, tag in enumerate(tags)}

    def pick(row, *names):
        for name in names:
            if name in col:
                v = row[col[name]]
                if v not in (".", "?", ""):
                    return v
        return None

    builder = _StructureBuilder("mmcif", source_hint=source_hint,
                                provenance=provenance)
    for row in rows:
        try:
            xyz = (float(pick(row, "Cartn_x")), float(pick(row, "Cartn_y")),
                   float(pick(row, "Cartn_z")))
            resnum_raw = pick(row, "auth_seq_id", "label_seq_id")
            resnum = int(resnum_raw)
        except (TypeError, ValueError):
            builder.malformed_lines += 1
            continue
        model = pick(row, "pdbx_PDB_model_num")
        builder.note_model_number(model)
        def _float(v):
            try:
                return float(v)
            except (TypeError, ValueError):
                return None
        builder.add_atom(
            record_type=(pick(row, "group_PDB") or "ATOM").upper(),
            chain=pick(row, "auth_asym_id", "label_asym_id") or "A",
            resnum=resnum,
            icode=pick(row, "pdbx_PDB_ins_code") or "",
            resname=pick(row, "auth_comp_id", "label_comp_id") or "UNK",
            atom=pick(row, "auth_atom_id", "label_atom_id") or "",
            altloc=pick(row, "label_alt_id") or "",
            xyz=xyz, occupancy=_float(pick(row, "occupancy")),
            bfactor=_float(pick(row, "B_iso_or_equiv")),
            element=pick(row, "type_symbol") or "")
    return builder.finish()


def parse_structure_text(text: str, fmt: Optional[str] = None,
                         source_hint: Optional[str] = None,
                         provenance: Optional[Provenance] = None) -> StructureRecord:
    fmt = (fmt or sniff_format(text)).lower()
    if fmt in ("pdb", "ent"):
        return parse_pdb_record(text, source_hint=source_hint, provenance=provenance)
    if fmt in ("mmcif", "cif"):
        return parse_mmcif_record(text, source_hint=source_hint, provenance=provenance)
    raise UnsupportedFormatError(
        f"Cannot parse structure from format {fmt!r}; expected PDB or mmCIF.")


def parse_structure_bytes(data, filename: str = "",
                          source_hint: Optional[str] = None,
                          provenance: Optional[Provenance] = None) -> StructureRecord:
    validated = validate_upload(data, filename=filename)
    if validated.format not in ("pdb", "mmcif"):
        raise UnsupportedFormatError(
            f"Expected a PDB/mmCIF structure file, got {validated.format}.")
    record = parse_structure_text(validated.text, fmt=validated.format,
                                  source_hint=source_hint, provenance=provenance)
    record.warnings = validated.warnings + record.warnings
    return record


# --------------------------------------------------------------------------
# Sequence validation / FASTA
# --------------------------------------------------------------------------

def validate_sequence(seq: str, *, allow_ambiguous: bool = True):
    """Validate a raw amino-acid sequence. Returns (cleaned, warnings).

    Standard 20 AA pass cleanly. Ambiguous codes X/B/Z/J/U/O are kept but
    flagged (they cannot be scored by 20-AA models). A terminal ``*`` stop
    is stripped with a warning; internal ``*``, gaps, digits, or other
    characters raise InputValidationError naming the offending positions.
    """
    if seq is None:
        raise InputValidationError("No sequence provided.")
    cleaned = re.sub(r"[\s\d]+", "", str(seq)).upper()
    warnings = []
    if not cleaned:
        raise InputValidationError("Sequence is empty.")
    if cleaned.endswith("*"):
        cleaned = cleaned[:-1]
        warnings.append("Terminal '*' stop symbol stripped.")
    if not cleaned:
        raise InputValidationError("Sequence is empty after removing the stop symbol.")
    bad = [(i + 1, c) for i, c in enumerate(cleaned)
           if c not in AA and c not in AMBIGUOUS_AA]
    if bad:
        shown = ", ".join(f"{c} at position {i}" for i, c in bad[:10])
        raise InputValidationError(
            f"Invalid character(s) in sequence: {shown}. Expected amino-acid "
            f"letters ({AA}, plus ambiguous X/B/Z/J/U/O).")
    ambiguous = sorted({c for c in cleaned if c in AMBIGUOUS_AA})
    if ambiguous:
        detail = ", ".join(f"{c}={AMBIGUOUS_AA[c]} "
                           f"(x{cleaned.count(c)})" for c in ambiguous)
        msg = (f"Ambiguous/non-standard residues present: {detail}. "
               "20-amino-acid models cannot score these positions.")
        if not allow_ambiguous:
            raise InputValidationError(msg)
        warnings.append(msg)
    if len(cleaned) > MAX_SEQUENCE_LENGTH:
        raise InputValidationError(
            f"Sequence is {len(cleaned)} aa; limit is {MAX_SEQUENCE_LENGTH} aa.")
    if len(cleaned) < 10:
        warnings.append(
            f"Sequence is only {len(cleaned)} aa; most structure/prediction "
            "tools need a longer chain.")
    return cleaned, warnings


_UNIPROT_HEADER_RE = re.compile(
    r"^(?:sp|tr)\|(?P<acc>[^|]+)\|(?P<entry>\S+)\s*(?P<rest>.*)$")


def _parse_fasta_header(header: str):
    """Return dict(accession, entry_id, name, gene, organism)."""
    header = header.strip()
    m = _UNIPROT_HEADER_RE.match(header)
    if m:
        rest = m.group("rest")
        name = re.split(r"\s+(?:OS|OX|GN|PE|SV)=", rest)[0].strip()
        gene_m = re.search(r"\bGN=(\S+)", rest)
        org_m = re.search(r"\bOS=(.+?)(?=\s+(?:OX|GN|PE|SV)=|$)", rest)
        return dict(accession=m.group("acc"), entry_id=m.group("entry"),
                    name=name, gene=gene_m.group(1) if gene_m else "",
                    organism=org_m.group(1).strip() if org_m else "")
    parts = header.split(None, 1)
    accession = parts[0].split("|")[-1] if parts else ""
    return dict(accession=accession, entry_id="",
                name=parts[1].strip() if len(parts) > 1 else "",
                gene="", organism="")


def parse_fasta(text: str):
    """Parse FASTA text into a list[ProteinRecord] (duplicates flagged)."""
    if not text or not text.strip():
        raise CorruptInputError("FASTA input is empty.")
    entries, header, seq_lines = [], None, []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith(">"):
            if header is not None:
                entries.append((header, "".join(seq_lines)))
            header, seq_lines = line[1:], []
        elif line:
            if header is None:
                raise CorruptInputError(
                    "FASTA sequence data found before any '>' header line.")
            seq_lines.append(line)
    if header is not None:
        entries.append((header, "".join(seq_lines)))
    if not entries:
        raise CorruptInputError("No FASTA records (lines starting with '>') found.")
    records = []
    seen_accessions, seen_sequences = {}, {}
    for header, raw_seq in entries:
        meta = _parse_fasta_header(header)
        if not raw_seq:
            raise CorruptInputError(f"FASTA record {header!r} has no sequence.")
        seq, warnings = validate_sequence(raw_seq)
        record = ProteinRecord(
            sequence=seq, warnings=warnings,
            provenance=Provenance(source="FASTA upload",
                                  source_id=meta["accession"],
                                  evidence=EvidenceCategory.EXTERNAL),
            **meta)
        if meta["accession"]:
            if meta["accession"] in seen_accessions:
                record.warnings.append(
                    f"Duplicate accession {meta['accession']} in FASTA input "
                    f"(first seen as record {seen_accessions[meta['accession']] + 1}).")
            else:
                seen_accessions[meta["accession"]] = len(records)
        if seq in seen_sequences:
            record.warnings.append(
                "Duplicate sequence: identical to FASTA record "
                f"{seen_sequences[seq] + 1}.")
        else:
            seen_sequences[seq] = len(records)
        records.append(record)
    return records


def parse_raw_sequence(text: str, name: str = "raw sequence") -> ProteinRecord:
    seq, warnings = validate_sequence(text)
    return ProteinRecord(
        name=name, sequence=seq, warnings=warnings,
        provenance=Provenance(source="raw sequence input",
                              evidence=EvidenceCategory.EXTERNAL))


def parse_sequence_input(text: str):
    """FASTA or raw sequence, auto-detected. Always returns list[ProteinRecord]."""
    if text and text.lstrip().startswith(">"):
        return parse_fasta(text)
    return [parse_raw_sequence(text)]


def load_input_bytes(data, filename: str = "", source_hint: Optional[str] = None):
    """One entry point for uploads.

    Returns a StructureRecord for PDB/mmCIF, or list[ProteinRecord] for
    FASTA/raw sequence. Raises InputValidationError subclasses with
    user-facing messages for oversized/corrupt/unsupported input.
    """
    validated = validate_upload(data, filename=filename)
    if validated.format in ("pdb", "mmcif"):
        record = parse_structure_text(validated.text, fmt=validated.format,
                                      source_hint=source_hint)
        record.warnings = validated.warnings + record.warnings
        return record
    records = parse_sequence_input(validated.text)
    for record in records:
        record.warnings = validated.warnings + record.warnings
    return records


# --------------------------------------------------------------------------
# Retrieval helpers (injectable fetcher; tests use fixtures/mocks)
# --------------------------------------------------------------------------

Fetcher = Callable[[str], object]  # url -> bytes | str
_USER_AGENT = "protein-inverse-folding-lab (educational research platform)"


def _default_fetcher(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            data = resp.read(MAX_UPLOAD_BYTES + 1)
    except (urllib.error.URLError, OSError) as exc:
        raise RetrievalError(f"Fetch failed for {url}: {exc}") from exc
    if len(data) > MAX_UPLOAD_BYTES:
        raise RetrievalError(f"Response from {url} exceeds the size limit.")
    return data


def _fetch_text(url: str, fetcher: Optional[Fetcher] = None) -> str:
    data = (fetcher or _default_fetcher)(url)
    if isinstance(data, bytes):
        return data.decode("utf-8", "replace")
    return str(data)


def _fetch_json(url: str, fetcher: Optional[Fetcher] = None):
    text = _fetch_text(url, fetcher)
    try:
        return json.loads(text)
    except (ValueError, TypeError) as exc:
        raise RetrievalError(f"Non-JSON response from {url}: {text[:120]!r}") from exc


_ACCESSION_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{2,14}$")
_PDB_ID_RE = re.compile(r"^[0-9][A-Za-z0-9]{3}$")


def validate_uniprot_accession(accession: str) -> str:
    acc = (accession or "").strip().upper()
    if not _ACCESSION_RE.match(acc):
        raise InputValidationError(
            f"{accession!r} is not a valid UniProt accession "
            "(expected e.g. P00698).")
    return acc


def validate_pdb_id(pdb_id: str) -> str:
    pid = (pdb_id or "").strip().upper()
    if not _PDB_ID_RE.match(pid):
        raise InputValidationError(
            f"{pdb_id!r} is not a valid PDB ID (expected 4 characters "
            "starting with a digit, e.g. 1LYZ).")
    return pid


def build_uniprot_search_query(query: Optional[str] = None, *,
                               name: Optional[str] = None,
                               gene: Optional[str] = None,
                               organism: Optional[str] = None,
                               reviewed_only: bool = False) -> str:
    """Build a UniProt fielded query from name/gene/organism parts."""
    def q(v):
        return '"' + str(v).replace('"', "") + '"'
    parts = []
    if query:
        parts.append(f"({query})")
    if name:
        parts.append(f"(protein_name:{q(name)})")
    if gene:
        parts.append(f"(gene:{q(gene)})")
    if organism:
        parts.append(f"(organism_name:{q(organism)})")
    if reviewed_only:
        parts.append("(reviewed:true)")
    if not parts:
        raise InputValidationError(
            "Provide a search query or at least one of name/gene/organism.")
    return " AND ".join(parts)


def _uniprot_entry_to_record(entry: dict, source_url: str = "") -> ProteinRecord:
    name = ""
    desc = entry.get("proteinDescription", {}) or {}
    try:
        name = desc["recommendedName"]["fullName"]["value"]
    except (KeyError, TypeError):
        try:
            name = desc["submissionNames"][0]["fullName"]["value"]
        except (KeyError, TypeError, IndexError):
            pass
    gene = ""
    genes = entry.get("genes") or []
    if genes:
        gene = ((genes[0].get("geneName") or {}).get("value") or "")
    seq_obj = entry.get("sequence") or {}
    sequence = seq_obj.get("value", "") or ""
    warnings = []
    if sequence:
        try:
            sequence, seq_warnings = validate_sequence(sequence)
            warnings.extend(seq_warnings)
        except InputValidationError as exc:
            warnings.append(f"UniProt sequence failed validation: {exc}")
    return ProteinRecord(
        accession=entry.get("primaryAccession", ""),
        entry_id=entry.get("uniProtkbId", ""),
        name=name, gene=gene,
        organism=(entry.get("organism") or {}).get("scientificName", ""),
        sequence=sequence,
        length=seq_obj.get("length") or (len(sequence) or None),
        reviewed=("reviewed" in (entry.get("entryType") or "")
                  and "unreviewed" not in (entry.get("entryType") or "")),
        warnings=warnings,
        provenance=Provenance(
            source="UniProt", source_id=entry.get("primaryAccession", ""),
            url=source_url, evidence=EvidenceCategory.EXTERNAL))


_UNIPROT_FIELDS = ("accession,id,protein_name,gene_names,organism_name,"
                   "length,reviewed,sequence")


def parse_uniprot_search_json(data, source_url: str = ""):
    """Parse a UniProt search response into disambiguation candidates.

    Returns every candidate as a ProteinRecord; choosing between them is
    the caller's (user's) job -- this layer never auto-picks one.
    """
    results = (data or {}).get("results") if isinstance(data, dict) else None
    if results is None:
        raise RetrievalError("Unexpected UniProt search response (no 'results').")
    return [_uniprot_entry_to_record(e, source_url) for e in results]


def parse_uniprot_entry_json(data, source_url: str = "") -> ProteinRecord:
    if not isinstance(data, dict) or "primaryAccession" not in data:
        raise RetrievalError("Unexpected UniProt entry response.")
    return _uniprot_entry_to_record(data, source_url)


def search_uniprot_candidates(query: Optional[str] = None, *,
                              name: Optional[str] = None,
                              gene: Optional[str] = None,
                              organism: Optional[str] = None,
                              reviewed_only: bool = False,
                              size: int = 25,
                              fetcher: Optional[Fetcher] = None):
    """Search UniProt by free text and/or name/gene/organism.

    Returns a disambiguation list of ProteinRecords (accession, name, gene,
    organism, length, reviewed). Never auto-chooses a hit.
    """
    q = build_uniprot_search_query(query, name=name, gene=gene,
                                   organism=organism,
                                   reviewed_only=reviewed_only)
    params = urllib.parse.urlencode(
        dict(query=q, fields=_UNIPROT_FIELDS, format="json",
             size=max(1, min(int(size), 100))))
    url = f"https://rest.uniprot.org/uniprotkb/search?{params}"
    return parse_uniprot_search_json(_fetch_json(url, fetcher), source_url=url)


def fetch_uniprot_accession(accession: str,
                            fetcher: Optional[Fetcher] = None) -> ProteinRecord:
    acc = validate_uniprot_accession(accession)
    params = urllib.parse.urlencode(dict(fields=_UNIPROT_FIELDS, format="json"))
    url = (f"https://rest.uniprot.org/uniprotkb/"
           f"{urllib.parse.quote(acc)}?{params}")
    return parse_uniprot_entry_json(_fetch_json(url, fetcher), source_url=url)


def fetch_rcsb_structure(pdb_id: str, fmt: str = "mmcif",
                         fetcher: Optional[Fetcher] = None) -> StructureRecord:
    """Fetch an experimental structure from RCSB PDB (files.rcsb.org)."""
    pid = validate_pdb_id(pdb_id)
    fmt = fmt.lower()
    if fmt not in ("mmcif", "cif", "pdb"):
        raise InputValidationError(f"RCSB format must be mmcif or pdb, got {fmt!r}.")
    ext = "pdb" if fmt == "pdb" else "cif"
    url = f"https://files.rcsb.org/download/{pid}.{ext}"
    text = _fetch_text(url, fetcher)
    if "404" in text[:200] or not text.strip():
        raise RetrievalError(f"No RCSB PDB entry {pid} (empty/404 response).")
    record = parse_structure_text(
        text, fmt="pdb" if fmt == "pdb" else "mmcif",
        source_hint="experimental",
        provenance=Provenance(source="RCSB PDB", source_id=pid, url=url,
                              method="experimental structure",
                              evidence=EvidenceCategory.EXTERNAL))
    return record


def fetch_alphafold_protein(accession: str,
                            fetcher: Optional[Fetcher] = None) -> ProteinRecord:
    """Fetch an AlphaFold DB model as a ProteinRecord with structure attached.

    The structure's confidence column is labelled pLDDT (that is what the
    AlphaFold B-factor column holds), provenance evidence=external: it is a
    prediction from AlphaFold DB, not an experimental structure.
    """
    acc = validate_uniprot_accession(accession)
    api_url = (f"https://alphafold.ebi.ac.uk/api/prediction/"
               f"{urllib.parse.quote(acc)}")
    pred_list = _fetch_json(api_url, fetcher)
    if not pred_list:
        raise RetrievalError(f"No AlphaFold model for {acc}.")
    pred = pred_list[0]
    pdb_url = pred.get("pdbUrl") or pred.get("cifUrl")
    if not pdb_url:
        raise RetrievalError(f"AlphaFold response for {acc} has no structure URL.")
    text = _fetch_text(pdb_url, fetcher)
    structure = parse_structure_text(
        text, fmt="mmcif" if pdb_url.endswith(".cif") else "pdb",
        source_hint="alphafold",
        provenance=Provenance(
            source="AlphaFold DB", source_id=acc, url=pdb_url,
            method="AlphaFold prediction (pLDDT in B-factor column)",
            evidence=EvidenceCategory.EXTERNAL,
            notes={"entry_id": pred.get("entryId", "")}))
    record = ProteinRecord(
        accession=pred.get("uniprotAccession", acc),
        name=pred.get("uniprotDescription", ""),
        gene=pred.get("gene", "") or "",
        organism=pred.get("organismScientificName", ""),
        sequence=structure.sequence(),
        structure=structure,
        warnings=list(structure.warnings),
        provenance=Provenance(source="AlphaFold DB", source_id=acc,
                              url=api_url, evidence=EvidenceCategory.EXTERNAL))
    return record


def fetch_alphafold_structure(accession: str,
                              fetcher: Optional[Fetcher] = None) -> StructureRecord:
    return fetch_alphafold_protein(accession, fetcher=fetcher).structure


# --------------------------------------------------------------------------
# L3 ΔΔG feature-source guard
# --------------------------------------------------------------------------
# The L3 stability head (assets/stability_head.json) was trained with
# ProteinMPNN vanilla v_48_020 log-odds as its mpnn_logodds feature
# (train mean -2.40, sd 1.94). Log-odds from Apon's own GNN (or LigandMPNN,
# or any other model) live on a different scale/calibration, so feeding
# them into the head silently produces numbers with no measured validity.
# No tested mapping between the two log-odds scales exists yet, therefore
# the core DISABLES ΔΔG for non-ProteinMPNN sources and returns an explicit
# unavailable PredictionRecord instead of a number. Re-enable only with a
# calibration mapping validated on held-out mutations.

_STABILITY_HEAD = None


def _load_stability_head(head=None, head_path: Optional[str] = None):
    global _STABILITY_HEAD
    if head is not None:
        return head
    if head_path is None and _STABILITY_HEAD is not None:
        return _STABILITY_HEAD
    path = head_path or os.path.join(HERE, "assets", "stability_head.json")
    with open(path) as fh:
        loaded = json.load(fh)
    if head_path is None:
        _STABILITY_HEAD = loaded
    return loaded


def log_odds_from_probs(probs, wt: str, mut: str, index: int,
                        source) -> TaggedLogOdds:
    """log[p(mut)/p(wt)] at one position, tagged with its model source.

    ``probs`` is an Lx20 array/list in AA order (ACDEFGHIKLMNPQRSTVWY).
    The tag is mandatory: untagged log-odds cannot pass the L3 guard.
    """
    row = probs[index]
    p_wt = max(float(row[AA.index(wt)]), 1e-12)
    p_mut = max(float(row[AA.index(mut)]), 1e-12)
    return TaggedLogOdds(value=math.log(p_mut / p_wt),
                         source=normalize_log_odds_source(source))


def predict_ddg_checked(wt: str, mut: str, log_odds, burial: float, *,
                        log_odds_source=None,
                        stability_head=None,
                        head_path: Optional[str] = None,
                        seq=None, cas=None, probs=None,
                        pos_index=None) -> PredictionRecord:
    """L3 ΔΔG prediction with a mandatory log-odds source check.

    ``log_odds`` may be a TaggedLogOdds or a float plus ``log_odds_source=``.
    Only ProteinMPNN log-odds are accepted (the head's training feature);
    own-GNN / LigandMPNN / unknown sources return an unavailable
    PredictionRecord explaining why, never a silently-computed number.
    ΔΔG < 0 = stabilising, kcal/mol. When full context (seq, Cα coords,
    Lx20 ProteinMPNN probs, pos_index) is supplied, the Round-4 MLP v2
    head (98 rich features, held-out ρ=0.744) is used; otherwise the
    18-feature ridge (ρ=0.700) fallback. Guard unchanged either way.
    """
    if isinstance(log_odds, TaggedLogOdds):
        source = log_odds.source
        value = float(log_odds.value)
    else:
        source = normalize_log_odds_source(log_odds_source)
        value = float(log_odds)
    wt, mut = (wt or "").upper(), (mut or "").upper()
    if wt not in AA or mut not in AA:
        return PredictionRecord.unavailable(
            "ddg_kcal_mol",
            f"ΔΔG head only covers the 20 standard amino acids; got {wt}->{mut}.",
            unit="kcal/mol",
            metadata={"log_odds_source": source.value})
    if source is not LogOddsSource.PROTEINMPNN:
        reason = (
            "ΔΔG unavailable: the L3 stability head was trained on "
            "ProteinMPNN log-odds, but this log-odds came from "
            f"'{source.value}'. The two scales are not calibrated against "
            "each other and no tested mapping exists, so computing ΔΔG "
            "here would produce an unvalidated number. Use ProteinMPNN "
            "probabilities for this backbone, or treat the log-odds itself "
            "as the (internal-model) signal.")
        return PredictionRecord.unavailable(
            "ddg_kcal_mol", reason, unit="kcal/mol",
            metadata={"log_odds_source": source.value,
                      "log_odds": value, "wt": wt, "mut": mut})
    if wt == mut:
        return PredictionRecord(
            kind="ddg_kcal_mol", value=0.0, unit="kcal/mol",
            provenance=Provenance(
                source="L3 stability head (ProteinMPNN log-odds)",
                evidence=EvidenceCategory.INTERNAL),
            metadata={"log_odds_source": source.value, "wt": wt, "mut": mut})
    if seq is not None and cas is not None and probs is not None \
            and pos_index is not None and stability_head is None \
            and head_path is None:
        try:
            import numpy as _np
            import stability_mlp_v2_inference as _mlp
            _probs = _np.asarray(probs, float)
            _logp = _np.log(_np.clip(_probs, 1e-12, None))
            _ddg = _mlp.predict_ddg(seq, _np.asarray(cas, float), _logp,
                                    int(pos_index) + 1, wt, mut)
            return PredictionRecord(
                kind="ddg_kcal_mol", value=float(_ddg), unit="kcal/mol",
                provenance=Provenance(
                    source="L3 stability MLP v2 (ProteinMPNN log-odds)",
                    method="3-seed MLP ensemble 98->64->32->1, NumPy export; "
                           "held-out Spearman ρ=0.744, FireProt ρ=0.629",
                    evidence=EvidenceCategory.INTERNAL),
                metadata={"log_odds_source": source.value, "log_odds": value,
                          "wt": wt, "mut": mut, "burial_ca10": float(burial),
                          "head": "stability_mlp_v2"})
        except Exception:
            pass  # fall through to ridge; never crash the UI on the head
    head = _load_stability_head(stability_head, head_path)
    chem = head["chemistry_tables"]
    hydro = chem["kyte_doolittle_hydrophobicity"]
    vol = chem["zamyatnin_volume_A3"]
    charge = chem["charge_pH7_approx"]
    alpha = chem["alphabet_order"]
    blosum = chem["blosum62_rows_in_alphabet_order"][alpha.index(wt)][alpha.index(mut)]
    d_charge = charge[mut] - charge[wt]
    d_hydro = hydro[mut] - hydro[wt]
    d_vol = (vol[mut] - vol[wt]) / 100.0
    burial = float(burial)
    feats = {
        "mpnn_logodds": value, "d_charge": d_charge,
        "abs_d_charge": abs(d_charge), "d_hydro_KD": d_hydro,
        "abs_d_hydro_KD": abs(d_hydro), "d_vol_100": d_vol,
        "abs_d_vol_100": abs(d_vol), "blosum62": blosum,
        "to_pro": float(mut == "P"), "from_pro": float(wt == "P"),
        "to_gly": float(mut == "G"), "from_gly": float(wt == "G"),
        "cys_change": float((wt == "C") != (mut == "C")),
        "aromatic_change": float((wt in "FWY") != (mut in "FWY")),
        "burial_ca10": burial, "burial_x_d_hydro": burial * d_hydro,
        "burial_x_abs_d_charge": burial * abs(d_charge),
        "burial_x_mpnn_logodds": burial * value,
    }
    ddg = head["intercept_train_mean_y"] + sum(
        f["standardised_coefficient"] * (feats[f["name"]] - f["train_mean"])
        / f["train_sd"] for f in head["features"])
    return PredictionRecord(
        kind="ddg_kcal_mol", value=float(ddg), unit="kcal/mol",
        provenance=Provenance(
            source="L3 stability head (ProteinMPNN log-odds)",
            method=head.get("model", "ridge stability head"),
            evidence=EvidenceCategory.INTERNAL),
        metadata={"log_odds_source": source.value, "log_odds": value,
                  "wt": wt, "mut": mut, "burial_ca10": burial})


def additive_ddg_checked(wt_seq: str, mut_seq: str, probs, burial, *,
                         log_odds_source=None,
                         stability_head=None,
                         head_path: Optional[str] = None,
                         cas=None) -> PredictionRecord:
    """Additive multi-mutation ΔΔG (epistasis ignored), source-guarded.

    ``probs`` is Lx20 in AA order; ``burial`` is a per-position sequence.
    If the log-odds source is not ProteinMPNN the whole sum is unavailable
    (a partial sum would be misleading).
    """
    source = normalize_log_odds_source(log_odds_source)
    if len(wt_seq) != len(mut_seq):
        return PredictionRecord.unavailable(
            "ddg_kcal_mol",
            f"Sequence length mismatch ({len(wt_seq)} vs {len(mut_seq)}); "
            "additive ΔΔG needs equal-length sequences.",
            unit="kcal/mol", metadata={"log_odds_source": source.value})
    total, n_mut = 0.0, 0
    for i, (wt, mut) in enumerate(zip(wt_seq, mut_seq)):
        if wt == mut:
            continue
        tagged = log_odds_from_probs(probs, wt, mut, i, source)
        pred = predict_ddg_checked(
            wt, mut, tagged, float(burial[i]),
            stability_head=stability_head, head_path=head_path,
            seq=wt_seq, cas=cas, probs=probs, pos_index=i)
        if not pred.available:
            pred.metadata["n_mutations"] = sum(
                1 for a, b in zip(wt_seq, mut_seq) if a != b)
            return pred
        total += pred.value
        n_mut += 1
    return PredictionRecord(
        kind="ddg_kcal_mol", value=float(total), unit="kcal/mol",
        warnings=["Additive sum of single-mutation ΔΔG predictions; "
                  "epistasis ignored, rough ranking only."] if n_mut > 1 else [],
        provenance=Provenance(
            source="L3 stability head (ProteinMPNN log-odds)",
            evidence=EvidenceCategory.INTERNAL),
        metadata={"log_odds_source": source.value, "n_mutations": n_mut})
