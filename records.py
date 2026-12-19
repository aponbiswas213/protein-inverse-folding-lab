"""Unified record types for the protein platform (Phase 1+2 reliability core).

Every value that reaches the UI should be traceable to one of these records,
which carry *provenance* (where it came from) and an *evidence category*
(how much it should be trusted), plus a warnings list that is never silently
dropped:

- ``verified``    -- measured / experimentally determined, or checked against
                     a held-out reference.
- ``external``    -- fetched from a third-party database (UniProt, RCSB PDB,
                     AlphaFold DB); trusted as that database's statement, not
                     re-verified here.
- ``internal``    -- produced by this platform's own trained models
                     (e.g. Apon's GNN, the L3 stability head when used with
                     its training feature source).
- ``heuristic``   -- assumed-formula / rule-of-thumb output; illustrative only.
- ``unavailable`` -- deliberately not computed (e.g. feature-source mismatch);
                     ``value`` is ``None`` and ``reason`` explains why.

Stdlib only. NumPy is used lazily in ``StructureRecord.to_legacy_dict`` so
this module stays importable without it.
"""
from __future__ import annotations

import dataclasses
import enum
from dataclasses import dataclass, field
from typing import Any, Optional

__all__ = [
    "EvidenceCategory", "Provenance", "LigandInfo", "ResidueRecord",
    "ChainRecord", "StructureRecord", "ProteinRecord", "PredictionRecord",
    "QualityReport", "structural_quality_report", "TaggedLogOdds",
    "LogOddsSource", "normalize_log_odds_source",
]


class EvidenceCategory(str, enum.Enum):
    VERIFIED = "verified"
    EXTERNAL = "external"
    INTERNAL = "internal"
    HEURISTIC = "heuristic"
    UNAVAILABLE = "unavailable"


def _evidence(value) -> EvidenceCategory:
    if isinstance(value, EvidenceCategory):
        return value
    try:
        return EvidenceCategory(str(value).strip().lower())
    except ValueError:
        return EvidenceCategory.HEURISTIC


@dataclass
class Provenance:
    """Where a record came from and how far to trust it."""

    source: str = "unknown"            # e.g. "UniProt", "RCSB PDB", "upload", "apon_gnn"
    source_id: str = ""                # accession / PDB id / filename
    url: str = ""
    method: str = ""                   # e.g. "AlphaFold DB prediction", "X-ray (RCSB)"
    evidence: EvidenceCategory = EvidenceCategory.EXTERNAL
    retrieved_at: str = ""             # ISO date, if fetched live
    notes: dict = field(default_factory=dict)

    def __post_init__(self):
        self.evidence = _evidence(self.evidence)

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d["evidence"] = self.evidence.value
        return d


# --------------------------------------------------------------------------
# Structure records
# --------------------------------------------------------------------------

_METAL_RESNAMES = {
    "ZN", "FE", "FE2", "MG", "MN", "CA", "NA", "K", "CU", "CU1", "NI", "CO",
    "MO", "W", "V", "CD", "HG", "PB", "AU", "AG", "PT", "LI", "RB", "CS",
    "SR", "BA", "AL", "CR", "SE",  # SE as free ion; SEC residue handled earlier
}
_WATER_RESNAMES = {"HOH", "WAT", "DOD", "H2O"}


@dataclass
class LigandInfo:
    """A HETATM group preserved as information (never silently dropped).

    Atom coordinates/names/elements are kept so the UI pocket view can use
    ligands from mmCIF/RCSB files too, not only PDB HETATM text. ``to_dict``
    omits the raw coordinates (quality reports stay compact); the legacy
    dict includes them (see ``StructureRecord.to_legacy_dict``).
    """

    resname: str
    chain: str = ""
    resnum: Optional[int] = None
    insertion_code: str = ""
    atom_count: int = 0
    elements: list = field(default_factory=list)
    atoms: list = field(default_factory=list)       # [(x, y, z), ...]
    atom_el: list = field(default_factory=list)     # element per atom
    atom_name: list = field(default_factory=list)   # atom name per atom

    @property
    def kind(self) -> str:
        if self.resname in _WATER_RESNAMES:
            return "water"
        if self.resname in _METAL_RESNAMES:
            return "metal/ion"
        return "ligand"

    def to_dict(self) -> dict:
        d = dataclasses.asdict(self)
        d.pop("atoms", None)
        d.pop("atom_el", None)
        d.pop("atom_name", None)
        d["kind"] = self.kind
        d["has_coordinates"] = bool(self.atoms)
        return d


@dataclass
class ResidueRecord:
    chain: str
    resnum: int
    insertion_code: str = ""
    aa: str = "X"               # one-letter; "X" if unknown/non-standard unmapped
    aa3: str = "UNK"            # original three-letter name, preserved verbatim
    atoms: dict = field(default_factory=dict)       # atom name -> (x, y, z)
    confidence: Optional[float] = None              # CA B-factor / pLDDT value
    is_nonstandard: bool = False
    altlocs_seen: list = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"{self.chain}:{self.aa3}{self.resnum}{self.insertion_code}"

    @property
    def missing_backbone(self) -> list:
        return [a for a in ("N", "CA", "C", "O") if a not in self.atoms]

    def to_dict(self) -> dict:
        return {
            "chain": self.chain, "resnum": self.resnum,
            "insertion_code": self.insertion_code, "aa": self.aa,
            "aa3": self.aa3, "atoms": sorted(self.atoms),
            "confidence": self.confidence,
            "is_nonstandard": self.is_nonstandard,
            "missing_backbone": self.missing_backbone,
        }


@dataclass
class ChainRecord:
    chain_id: str
    residues: list = field(default_factory=list)    # list[ResidueRecord]

    @property
    def sequence(self) -> str:
        return "".join(r.aa for r in self.residues)

    @property
    def ca_residues(self) -> list:
        return [r for r in self.residues if "CA" in r.atoms]

    def to_dict(self) -> dict:
        return {"chain_id": self.chain_id, "n_residues": len(self.residues),
                "sequence": self.sequence}


@dataclass
class StructureRecord:
    """A parsed structure: all chains, ligands, warnings, provenance.

    ``confidence_source`` labels what the B-factor column actually means for
    this structure -- ``"pLDDT"`` only when the source is AlphaFold,
    ``"B-factor"`` for experimental structures, ``"unknown"`` otherwise.
    UI code must use this label instead of assuming pLDDT.
    """

    chains: list = field(default_factory=list)      # list[ChainRecord]
    ligands: list = field(default_factory=list)     # list[LigandInfo]
    warnings: list = field(default_factory=list)
    provenance: Provenance = field(default_factory=Provenance)
    format: str = ""                                # "pdb" | "mmcif"
    confidence_source: str = "unknown"              # "pLDDT" | "B-factor" | "unknown"
    models_seen: int = 1
    title: str = ""

    @property
    def evidence(self) -> EvidenceCategory:
        return self.provenance.evidence

    @property
    def chain_ids(self) -> list:
        return [c.chain_id for c in self.chains]

    def get_chain(self, chain_id: str) -> ChainRecord:
        for c in self.chains:
            if c.chain_id == chain_id:
                return c
        raise ValueError(
            f"Chain {chain_id!r} not in structure (chains: {self.chain_ids}).")

    def default_chain(self) -> ChainRecord:
        """Chain with the most CA residues (legacy ``parse_pdb_text`` rule)."""
        if not self.chains:
            raise ValueError("Structure has no protein chains.")
        return max(self.chains, key=lambda c: len(c.ca_residues))

    def sequence(self, chain: Optional[str] = None) -> str:
        ch = self.get_chain(chain) if chain else self.default_chain()
        return "".join(r.aa for r in ch.ca_residues)

    def quality_report(self) -> "QualityReport":
        return structural_quality_report(self)

    def to_dict(self) -> dict:
        return {
            "format": self.format, "title": self.title,
            "confidence_source": self.confidence_source,
            "models_seen": self.models_seen,
            "chains": [c.to_dict() for c in self.chains],
            "ligands": [lig.to_dict() for lig in self.ligands],
            "warnings": list(self.warnings),
            "provenance": self.provenance.to_dict(),
        }

    def to_legacy_dict(self, chain: Optional[str] = None) -> dict:
        """Dict shape historically returned by ``protein_core.parse_pdb_text``.

        All legacy keys are preserved (seq, aa3, nums, ca, backbone, atoms,
        atom_res, atom_el, atom_name, plddt, neigh, chains, chain); new keys
        are additive: warnings, ligands, confidence_source,
        insertion_codes, quality. ``plddt`` keeps its legacy name but holds
        whatever ``confidence_source`` says -- check that label before
        calling it pLDDT in the UI.
        """
        import numpy as np

        ch = self.get_chain(chain) if chain else self.default_chain()
        res = ch.ca_residues
        if not res:
            raise ValueError(
                f"No protein residues with CA atoms found in chain {ch.chain_id!r}.")
        ca = np.array([r.atoms["CA"] for r in res], dtype=np.float64)
        backbone = np.array(
            [[r.atoms.get(a, r.atoms["CA"]) for a in ("N", "CA", "C", "O")]
             for r in res], dtype=np.float64)
        atom_xyz, atom_res, atom_el, atom_name = [], [], [], []
        for i, r in enumerate(res):
            for name, xyz in r.atoms.items():
                el = "".join(c for c in name if c.isalpha())[:1].upper()
                if name.startswith(("SE", "SD")):
                    el = "SE" if name.startswith("SE") else "S"
                if el == "H":
                    continue
                atom_xyz.append(xyz)
                atom_res.append(i)
                atom_el.append(el)
                atom_name.append(name)
        L = len(res)
        d = np.linalg.norm(ca[:, None] - ca[None], axis=2)
        neigh = ((d < 10) & (np.abs(np.arange(L)[:, None]
                                    - np.arange(L)[None]) > 1)).sum(1)
        return dict(
            seq="".join(r.aa for r in res),
            aa3=[r.aa3 for r in res],
            nums=np.array([r.resnum for r in res]),
            insertion_codes=[r.insertion_code for r in res],
            ca=ca, backbone=backbone,
            atoms=np.array(atom_xyz, dtype=np.float64).reshape(-1, 3),
            atom_res=np.array(atom_res), atom_el=atom_el, atom_name=atom_name,
            plddt=np.array([r.confidence if r.confidence is not None else 0.0
                            for r in res], dtype=np.float64),
            confidence_source=self.confidence_source,
            neigh=neigh, chains=self.chain_ids, chain=ch.chain_id,
            ligands=[dict(lig.to_dict(), atoms=[list(xyz) for xyz in lig.atoms],
                          atom_el=list(lig.atom_el),
                          atom_name=list(lig.atom_name))
                     for lig in self.ligands],
            warnings=list(self.warnings),
            quality=self.quality_report().to_dict(),
            provenance=self.provenance.to_dict(),
        )


# --------------------------------------------------------------------------
# Protein / prediction records
# --------------------------------------------------------------------------

@dataclass
class ProteinRecord:
    """A protein identity + (optional) sequence and structure."""

    accession: str = ""
    name: str = ""
    gene: str = ""
    organism: str = ""
    sequence: str = ""
    length: Optional[int] = None
    reviewed: Optional[bool] = None
    entry_id: str = ""                              # e.g. LYSC_CHICK
    structure: Optional[StructureRecord] = None
    warnings: list = field(default_factory=list)
    provenance: Provenance = field(default_factory=Provenance)

    def __post_init__(self):
        if self.length is None and self.sequence:
            self.length = len(self.sequence)

    @property
    def evidence(self) -> EvidenceCategory:
        return self.provenance.evidence

    def disambiguation_label(self) -> str:
        bits = [self.name or self.accession or "unknown"]
        if self.gene:
            bits.append(f"gene {self.gene}")
        if self.organism:
            bits.append(self.organism)
        tail = self.accession
        if self.length:
            tail += f", {self.length} aa"
        if self.reviewed:
            tail += ", reviewed"
        return " — ".join(bits) + (f" ({tail})" if tail else "")

    def to_dict(self) -> dict:
        return {
            "accession": self.accession, "name": self.name,
            "gene": self.gene, "organism": self.organism,
            "sequence": self.sequence, "length": self.length,
            "reviewed": self.reviewed, "entry_id": self.entry_id,
            "warnings": list(self.warnings),
            "provenance": self.provenance.to_dict(),
            "structure": self.structure.to_dict() if self.structure else None,
        }


@dataclass
class PredictionRecord:
    """One predicted quantity, or an explicit unavailable result.

    ``available=False`` with ``value=None`` is how the core refuses to
    compute something it cannot defend (e.g. L3 ΔΔG from non-ProteinMPNN
    log-odds) instead of silently returning a number.
    """

    kind: str                                       # e.g. "ddg_kcal_mol"
    value: Optional[float] = None
    unit: str = ""
    available: bool = True
    reason: str = ""                                # why unavailable
    warnings: list = field(default_factory=list)
    provenance: Provenance = field(
        default_factory=lambda: Provenance(evidence=EvidenceCategory.INTERNAL))
    metadata: dict = field(default_factory=dict)

    @property
    def evidence(self) -> EvidenceCategory:
        if not self.available:
            return EvidenceCategory.UNAVAILABLE
        return self.provenance.evidence

    @classmethod
    def unavailable(cls, kind: str, reason: str, unit: str = "",
                    warnings: Optional[list] = None,
                    metadata: Optional[dict] = None) -> "PredictionRecord":
        return cls(kind=kind, value=None, unit=unit, available=False,
                   reason=reason, warnings=list(warnings or [reason]),
                   provenance=Provenance(
                       source="protein platform core",
                       evidence=EvidenceCategory.UNAVAILABLE),
                   metadata=dict(metadata or {}))

    def to_dict(self) -> dict:
        return {
            "kind": self.kind, "value": self.value, "unit": self.unit,
            "available": self.available, "reason": self.reason,
            "evidence": self.evidence.value,
            "warnings": list(self.warnings),
            "provenance": self.provenance.to_dict(),
            "metadata": dict(self.metadata),
        }


# --------------------------------------------------------------------------
# Tagged log-odds (L3 feature-source guard)
# --------------------------------------------------------------------------

class LogOddsSource(str, enum.Enum):
    PROTEINMPNN = "proteinmpnn"
    LIGANDMPNN = "ligandmpnn"
    OWN_GNN = "own_gnn"
    UNKNOWN = "unknown"


_LOG_ODDS_ALIASES = {
    "proteinmpnn": LogOddsSource.PROTEINMPNN,
    "protein_mpnn": LogOddsSource.PROTEINMPNN,
    "mpnn": LogOddsSource.PROTEINMPNN,
    "proteinmpnn_vanilla": LogOddsSource.PROTEINMPNN,
    "proteinmpnn_v_48_020": LogOddsSource.PROTEINMPNN,
    "ligandmpnn": LogOddsSource.LIGANDMPNN,
    "ligand_mpnn": LogOddsSource.LIGANDMPNN,
    "own_gnn": LogOddsSource.OWN_GNN,
    "apon_gnn": LogOddsSource.OWN_GNN,
    "apon's_gnn": LogOddsSource.OWN_GNN,
    "gnn": LogOddsSource.OWN_GNN,
    "geometric_mlp": LogOddsSource.OWN_GNN,
    "mlp": LogOddsSource.OWN_GNN,
}


def normalize_log_odds_source(source) -> LogOddsSource:
    """Map a free-form source tag to a LogOddsSource; unrecognised -> UNKNOWN.

    UNKNOWN is deliberately not ProteinMPNN: an untagged log-odds value must
    never silently pass the L3 feature-source check.
    """
    if isinstance(source, LogOddsSource):
        return source
    if source is None:
        return LogOddsSource.UNKNOWN
    key = str(source).strip().lower().replace(" ", "_").replace("-", "_")
    return _LOG_ODDS_ALIASES.get(key, LogOddsSource.UNKNOWN)


@dataclass
class TaggedLogOdds:
    """A log[p(mut)/p(wt)] value that cannot lose its source tag."""

    value: float
    source: LogOddsSource = LogOddsSource.UNKNOWN

    def __post_init__(self):
        self.source = normalize_log_odds_source(self.source)


# --------------------------------------------------------------------------
# Structural quality report
# --------------------------------------------------------------------------

@dataclass
class QualityReport:
    n_chains: int = 0
    chains: list = field(default_factory=list)      # per-chain summary dicts
    n_residues: int = 0
    n_ca_residues: int = 0
    residues_missing_ca: list = field(default_factory=list)
    residues_missing_backbone: list = field(default_factory=list)
    numbering_gaps: list = field(default_factory=list)
    nonstandard_residues: list = field(default_factory=list)
    ligands: list = field(default_factory=list)
    n_waters: int = 0
    confidence_source: str = "unknown"
    confidence_mean: Optional[float] = None
    confidence_min: Optional[float] = None
    models_seen: int = 1
    warnings: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return dataclasses.asdict(self)

    def summary_lines(self) -> list:
        lines = [
            f"{self.n_chains} chain(s), {self.n_residues} residues "
            f"({self.n_ca_residues} with CA)",
            f"confidence column: {self.confidence_source}"
            + (f" (mean {self.confidence_mean:.1f}, min {self.confidence_min:.1f})"
               if self.confidence_mean is not None else ""),
        ]
        if self.ligands:
            lines.append("ligands/ions: " + ", ".join(
                f"{lig['resname']} ({lig['kind']}, chain {lig['chain'] or '?'})"
                for lig in self.ligands))
        if self.n_waters:
            lines.append(f"{self.n_waters} water(s) present (not modelled)")
        if self.residues_missing_ca:
            lines.append(f"{len(self.residues_missing_ca)} residue(s) missing CA: "
                         + ", ".join(self.residues_missing_ca[:8]))
        if self.numbering_gaps:
            lines.append("numbering gaps (missing residues?): "
                         + "; ".join(self.numbering_gaps[:8]))
        lines.extend(f"warning: {w}" for w in self.warnings)
        return lines


def structural_quality_report(structure: StructureRecord) -> QualityReport:
    """Summarise chains/residues/missing atoms/ligands/confidence/warnings."""
    rep = QualityReport(
        n_chains=len(structure.chains),
        confidence_source=structure.confidence_source,
        models_seen=structure.models_seen,
        warnings=list(structure.warnings),
    )
    conf = []
    for ch in structure.chains:
        rep.chains.append({
            "chain_id": ch.chain_id,
            "n_residues": len(ch.residues),
            "n_ca_residues": len(ch.ca_residues),
            "first_resnum": ch.residues[0].resnum if ch.residues else None,
            "last_resnum": ch.residues[-1].resnum if ch.residues else None,
        })
        rep.n_residues += len(ch.residues)
        rep.n_ca_residues += len(ch.ca_residues)
        prev = None
        for r in ch.residues:
            if "CA" not in r.atoms:
                rep.residues_missing_ca.append(r.label)
            elif r.missing_backbone:
                rep.residues_missing_backbone.append(
                    f"{r.label} missing {','.join(r.missing_backbone)}")
            if r.is_nonstandard:
                rep.nonstandard_residues.append(f"{r.label} as {r.aa}")
            if r.confidence is not None:
                conf.append(r.confidence)
            if (prev is not None and not r.insertion_code
                    and not prev.insertion_code
                    and r.resnum > prev.resnum + 1):
                rep.numbering_gaps.append(
                    f"chain {ch.chain_id}: {prev.resnum} -> {r.resnum} "
                    f"({r.resnum - prev.resnum - 1} residue(s) absent)")
            prev = r
    for lig in structure.ligands:
        if lig.kind == "water":
            rep.n_waters += 1
        else:
            rep.ligands.append(lig.to_dict())
    if conf:
        rep.confidence_mean = float(sum(conf) / len(conf))
        rep.confidence_min = float(min(conf))
    return rep
