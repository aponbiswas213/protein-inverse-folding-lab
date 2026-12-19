"""Connector message models for the protein inverse-folding platform.

Every inter-layer message is a versioned, provenance-tagged dataclass.
Micro-detail conventions (frozen, see mega files):
- coordinates in angstrom (A), temperatures in degC, energies in kcal/mol
- burial = C-alpha neighbours within 10 A (neighbors10), sequential +/-1 excluded in L1 stats
- RSA = relative solvent accessibility, 0..~1.5 (Shrake-Rupley / max ASA)
- delta-delta-G sign: ddg < 0 stabilising, ddg > 0 destabilising (project standard)
- log-odds = ln[p(mutant)/p(wildtype)] natural log
- pLDDT 0..100; probabilities sum to 1 within 1e-3
Leakage: coding DNA/mRNA sequence, native codons, PTM-site identity and
neighbour amino-acid identities must never enter inverse-folding inputs.
"""
from __future__ import annotations
from dataclasses import dataclass, field, asdict
from typing import Any

SCHEMA_VERSION = "1.0.0"
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
FORBIDDEN_LEAKAGE_FIELDS = {
    "coding_dna_sequence", "cds", "mrna_sequence", "native_codons",
    "codon_sequence_input", "ptm_sites", "phosphorylation_sites",
    "neighbour_amino_acid_identities", "neighbor_amino_acid_identities",
    "gene_id_as_feature", "native_sequence_as_input",
}
STATUSES = {"trained", "measured", "prototype", "null", "assumed", "pending"}


class ConnectorValidationError(ValueError):
    pass


def _scan_leakage(obj: Any, path: str = "") -> None:
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FORBIDDEN_LEAKAGE_FIELDS:
                raise ConnectorValidationError(f"leakage field forbidden at {path}.{k}")
            _scan_leakage(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            _scan_leakage(v, f"{path}[{i}]")


@dataclass
class Provenance:
    source: str                      # e.g. AlphaFoldDB, RCSB-PDB, upload, ProteinMPNN
    status: str = "measured"         # trained|measured|prototype|null|assumed|pending
    model: str | None = None
    dataset: str | None = None
    dataset_size: str | None = None
    licence: str | None = None
    notes: str | None = None

    def validate(self):
        if self.status not in STATUSES:
            raise ConnectorValidationError(f"bad provenance.status {self.status!r}")


@dataclass
class Message:
    protein_id: str                  # UniProt accession, PDB id, or upload/design id
    provenance: Provenance
    schema_version: str = SCHEMA_VERSION
    message_type: str = "Message"

    def validate(self):
        if self.schema_version != SCHEMA_VERSION:
            raise ConnectorValidationError(
                f"schema_version {self.schema_version} != supported {SCHEMA_VERSION}; migrate, do not silently accept")
        if not self.protein_id:
            raise ConnectorValidationError("protein_id required")
        self.provenance.validate()
        _scan_leakage(self.to_dict())

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict):
        d = dict(d)
        d["provenance"] = Provenance(**d["provenance"])
        obj = cls(**d)
        obj.validate()
        return obj


def _check_aa(aa: str, name: str):
    if aa not in AMINO_ACIDS:
        raise ConnectorValidationError(f"{name}={aa!r} not a standard amino acid")


@dataclass
class ResidueFeatures(Message):
    """Per-residue structural features shared by L1/L3/L4/L6 (burial defined once)."""
    position: int = 1                # 1-based, in the stated numbering
    numbering: str = "mature"        # mature|precursor|pdb_auth|design
    wildtype: str | None = None      # label/evaluation only, never an L1 input feature
    plddt: float | None = None       # 0..100, AlphaFold confidence
    neighbors10: int | None = None   # burial: Ca neighbours <10 A
    rsa: float | None = None         # relative solvent accessibility
    secondary_structure: str | None = None  # H|E|C
    interface: bool = False          # within 5 A of ligand/partner atoms
    ca_xyz_A: list[float] | None = None
    message_type: str = "ResidueFeatures"

    def validate(self):
        super().validate()
        if self.position < 1:
            raise ConnectorValidationError("position is 1-based")
        if self.wildtype:
            _check_aa(self.wildtype, "wildtype")
        if self.plddt is not None and not (0 <= self.plddt <= 100):
            raise ConnectorValidationError("plddt outside 0..100")
        if self.neighbors10 is not None and self.neighbors10 < 0:
            raise ConnectorValidationError("neighbors10 negative")
        if self.rsa is not None and not (0 <= self.rsa <= 1.5):
            raise ConnectorValidationError("rsa outside 0..1.5")
        if self.ca_xyz_A is not None and len(self.ca_xyz_A) != 3:
            raise ConnectorValidationError("ca_xyz_A must be [x,y,z] angstrom")


@dataclass
class ProteinStructure(Message):
    """L0/L7 structure entry point: library, AlphaFold accession fetch, or upload."""
    source_kind: str = "alphafold_accession"  # library|alphafold_accession|pdb_upload|pdb_id|designed_backbone
    chain_id: str = "A"
    length: int = 0
    sequence: str | None = None      # evaluation/display; banned as inverse-folding input
    mean_plddt: float | None = None
    residues: list[dict] = field(default_factory=list)  # ResidueFeatures dicts
    pdb_text_ref: str | None = None  # path/URL reference, not inline bulk
    signal_peptide_trimmed: bool = False
    message_type: str = "ProteinStructure"

    def validate(self):
        super().validate()
        if self.length < 0:
            raise ConnectorValidationError("length negative")
        if self.sequence:
            bad = set(self.sequence) - set(AMINO_ACIDS + "XU")
            if bad:
                raise ConnectorValidationError(f"sequence has invalid residues {bad}")
            if self.length and len(self.sequence) != self.length:
                raise ConnectorValidationError("sequence length != length")
        for r in self.residues:
            ResidueFeatures.from_dict(r)


@dataclass
class SequenceProbabilities(Message):
    """L1/L2 output: per-position amino-acid probabilities from shape (+context)."""
    position: int = 1
    probabilities: dict[str, float] = field(default_factory=dict)  # AA -> p, sums to 1
    top_aa: str | None = None
    confidence: float | None = None  # calibrated P(top is native), per-stratum isotonic L1.2
    stratum: str | None = None       # core|mid|surface|interface
    abstain: bool = False            # L1.3 policy: below coverage threshold
    context: str = "shape_only"      # shape_only|ligand_on|ligand_shuffled|environment|omics_prior
    message_type: str = "SequenceProbabilities"

    def validate(self):
        super().validate()
        if not self.probabilities:
            raise ConnectorValidationError("probabilities required")
        for aa, p in self.probabilities.items():
            _check_aa(aa, "probability key")
            if not (0 <= p <= 1):
                raise ConnectorValidationError("probability outside 0..1")
        s = sum(self.probabilities.values())
        if abs(s - 1.0) > 1e-3:
            raise ConnectorValidationError(f"probabilities sum to {s}, not 1")
        if self.top_aa:
            _check_aa(self.top_aa, "top_aa")
        if self.confidence is not None and not (0 <= self.confidence <= 1):
            raise ConnectorValidationError("confidence outside 0..1")


@dataclass
class BindingContext(Message):
    """L2: ligand/partner context. Shuffled control is a first-class value."""
    ligand_id: str | None = None
    ligand_name: str | None = None
    condition: str = "ligand_on"     # ligand_on|ligand_off|ligand_shuffled
    interface_positions: list[int] = field(default_factory=list)  # within 5 A
    pocket_shape_score: float | None = None
    pocket_chemistry_score: float | None = None
    retrieval_auroc_ref: str | None = None
    message_type: str = "BindingContext"

    def validate(self):
        super().validate()
        if self.condition not in {"ligand_on", "ligand_off", "ligand_shuffled"}:
            raise ConnectorValidationError("bad binding condition")


@dataclass
class MutationEffect(Message):
    """L3: separate knobs, never folded into one burden scalar."""
    position: int = 1
    wildtype: str = "A"
    mutant: str = "G"
    origin: str = "dna_mutation"     # dna_mutation|mistranslation
    mpnn_logodds: float | None = None       # ln[p(mut)/p(wt)]
    ddg_kcal_mol: float | None = None       # <0 stabilising, >0 destabilising
    ddg_sign_convention: str = "negative_stabilising"
    function_score: float | None = None     # DMS-head ranking score, assay-specific
    binding_ddg_kcal_mol: float | None = None
    neighbors10: int | None = None
    rsa: float | None = None
    message_type: str = "MutationEffect"

    def validate(self):
        super().validate()
        _check_aa(self.wildtype, "wildtype"); _check_aa(self.mutant, "mutant")
        if self.ddg_sign_convention != "negative_stabilising":
            raise ConnectorValidationError("ddg sign convention must be negative_stabilising; convert at source")
        if self.origin not in {"dna_mutation", "mistranslation"}:
            raise ConnectorValidationError("bad mutation origin")


@dataclass
class EnvironmentContext(Message):
    """L4: organism/environment adapter inputs. pH gated by compartment."""
    organism: str | None = None
    topt_c: float | None = None      # optimal growth temperature, degC
    temperature_c: float | None = None
    ph: float | None = None
    compartment: str | None = None   # cytosol|secreted|periplasm|membrane|extracellular
    pressure_atm: float | None = None  # deferred: no joinable labelled dataset
    adapter_lambda: float | None = None  # 0 = adapter off (neutral = layer below)
    delta_nll: float | None = None   # nats/residue vs layer below; negative = better
    message_type: str = "EnvironmentContext"

    def validate(self):
        super().validate()
        for name in ("topt_c", "temperature_c"):
            v = getattr(self, name)
            if v is not None and not (-10 <= v <= 130):
                raise ConnectorValidationError(f"{name} outside plausible -10..130 C")
        if self.ph is not None and self.compartment == "cytosol":
            raise ConnectorValidationError(
                "external pH must not be applied to cytosolic proteins (pH homeostasis); compartment-gate it")
        if self.adapter_lambda is not None and not (0 <= self.adapter_lambda <= 1):
            raise ConnectorValidationError("adapter_lambda outside 0..1")


@dataclass
class OmicsContext(Message):
    """L5: legitimate non-coding context only. Coding sequence is leakage."""
    localization: str | None = None  # membrane|secreted|cytosol|nucleus|mitochondrion|other
    expression_tpm: float | None = None
    host_organism: str | None = None
    codon_adaptation: float | None = None   # designed-sequence output metric, not input
    pause_sites_preserved: str | None = None  # e.g. "4/7"
    trna_pool_ref: str | None = None
    substitute_ratio: float | None = None   # mistranslation scenario r
    discrimination_factor: float | None = None  # D; q = r*s*(1-e) form in report
    proofreading_efficiency: float | None = None  # e in 0..1
    message_type: str = "OmicsContext"

    def validate(self):
        super().validate()
        if self.expression_tpm is not None and self.expression_tpm < 0:
            raise ConnectorValidationError("expression_tpm negative")
        if self.proofreading_efficiency is not None and not (0 <= self.proofreading_efficiency <= 1):
            raise ConnectorValidationError("proofreading_efficiency outside 0..1")


@dataclass
class MacroscopicEffect(Message):
    """L6-macro: aggregation propensity and exposure kept separate, then coupled."""
    position: int = 1
    wildtype: str = "A"
    mutant: str = "G"
    aggregation_propensity_delta: float | None = None  # intrinsic, alone AUROC 0.421
    exposure: float | None = None                      # RSA / destabilisation-driven
    coupled_aggregation_delta: float | None = None     # propensity x exposure, AUROC 0.669
    lof_composite: float | None = None                 # assumed weights, not clinical
    gof_flag: bool = False                             # exploratory flag only, no fake score
    clinical_claim: bool = False                       # must stay False
    message_type: str = "MacroscopicEffect"

    def validate(self):
        super().validate()
        _check_aa(self.wildtype, "wildtype"); _check_aa(self.mutant, "mutant")
        if self.clinical_claim:
            raise ConnectorValidationError("L6 is not a clinical predictor; clinical_claim must be False")


@dataclass
class DesignedProtein(Message):
    """Design studio output: a NEW sequence for a backbone (or edited variant).

    A design is a hypothesis, not a validated protein: backbone is inherited,
    refolding/experimental validation is a separate step.
    """
    design_id: str = ""
    parent_protein_id: str | None = None
    sequence: str = ""
    design_method: str = "proteinmpnn_sample"  # proteinmpnn_sample|ligandmpnn_sample|own_gnn|manual_mutation|consensus
    sampling_temperature: float | None = None
    fixed_positions: list[int] = field(default_factory=list)
    native_recovery: float | None = None       # fraction identical to native, if known
    mean_confidence: float | None = None
    predicted_ddg_vs_parent: float | None = None
    codon_design_host: str | None = None
    designed_codon_sequence: str | None = None  # OUTPUT of L5 designer, never an L1 input
    experimentally_validated: bool = False
    warnings: list[str] = field(default_factory=list)
    message_type: str = "DesignedProtein"

    def validate(self):
        # designed codons are an output; temporarily exempt from leakage scan key name
        if not self.design_id:
            raise ConnectorValidationError("design_id required")
        if not self.sequence or set(self.sequence) - set(AMINO_ACIDS):
            raise ConnectorValidationError("designed sequence must be standard amino acids")
        if self.native_recovery is not None and not (0 <= self.native_recovery <= 1):
            raise ConnectorValidationError("native_recovery outside 0..1")
        # run base checks without flagging designed_codon_sequence (not in forbidden set)
        super().validate()


MESSAGE_TYPES = {c.__name__: c for c in [
    ProteinStructure, ResidueFeatures, SequenceProbabilities, BindingContext,
    MutationEffect, EnvironmentContext, OmicsContext, MacroscopicEffect, DesignedProtein]}


def validate_payload(d: dict):
    """Validate any connector payload dict by its message_type."""
    _scan_leakage(d)
    cls = MESSAGE_TYPES.get(d.get("message_type", ""))
    if cls is None:
        raise ConnectorValidationError(f"unknown message_type {d.get('message_type')!r}")
    return cls.from_dict(d)
