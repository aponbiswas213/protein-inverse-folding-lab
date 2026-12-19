"""Runtime connector wiring for the Streamlit app (Phase 6).

Validates, at app runtime, the two dict shapes that cross layer boundaries:

1. ``PredictionRecord``-like dicts (``records.PredictionRecord.to_dict()``):
   provenance required, evidence category in the records.py enum, an
   unavailable prediction must carry ``value=None`` + a reason, and ddG
   predictions must obey the project sign convention
   (ddG < 0 stabilising, ddG > 0 destabilising, unit kcal/mol).
2. Connector payloads (``platform/connectors`` schemas, v1.0.0): required
   fields, ``schema_version`` const, provenance ``status`` enum, and the
   field-level rules mirrored from ``platform/connectors/models.py``.

Both shapes are scanned recursively for leakage fields (coding DNA / mRNA /
native codons / PTM sites / neighbour identities ...). Coding-sequence
information must never enter an inverse-folding input; the one exemption is
``designed_codon_sequence`` inside a ``DesignedProtein`` payload, where it is
an *output* of the codon designer, never an input.

Schema source: if the JSON schemas are reachable (env var
``PROTEIN_CONNECTOR_SCHEMA_DIR``, or ``../../platform/connectors/schemas``
relative to this file in the repo checkout) they are loaded and checked with
a small built-in validator for the JSON-Schema subset those files use
(type / required / properties / enum / const / not-anyOf-required). In the
deployed Streamlit app, where ``platform/`` is not shipped, an embedded
mirror of the v1.0.0 required-field/type/enum spec is used instead, so
validation never silently turns off. ``ValidationResult.schema_source``
says which path ran ("json_schema:<dir>" or "embedded_v1.0.0").

Stdlib only (NumPy scalars are accepted by duck-typing, never imported).

Typical app.py wiring::

    from connector_runtime import validate_prediction_record, assert_valid

    pred = ddg_prediction(...)            # PredictionRecord
    result = validate_prediction_record(pred.to_dict())
    if not result.ok:
        st.warning("Prediction failed connector validation: "
                   + "; ".join(result.errors))
        # withhold the number rather than display an untraceable value

    payload = prediction_record_to_mutation_effect(
        pred.to_dict(), protein_id=acc, position=pos,
        wildtype=wt, mutant=mut, neighbors10=neigh)
    assert_valid(payload)                 # raises ConnectorRuntimeError
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass, field
from typing import Any, Iterable, Optional

__all__ = [
    "SCHEMA_VERSION", "EVIDENCE_CATEGORIES", "PROVENANCE_STATUSES",
    "FORBIDDEN_LEAKAGE_FIELDS", "MESSAGE_TYPES", "DDG_SIGN_CONVENTION",
    "ConnectorRuntimeError", "ValidationResult",
    "validate_prediction_record", "validate_connector_payload",
    "validate_any", "validate_batch", "assert_valid",
    "scan_leakage", "prediction_record_to_mutation_effect",
    "probabilities_to_sequence_probabilities",
]

SCHEMA_VERSION = "1.0.0"
AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"

# records.py EvidenceCategory
EVIDENCE_CATEGORIES = {"verified", "external", "internal", "heuristic",
                       "unavailable"}
# platform/connectors/models.py STATUSES
PROVENANCE_STATUSES = {"trained", "measured", "prototype", "null",
                       "assumed", "pending"}
# evidence (records.py) -> provenance status (connectors), for conversion.
EVIDENCE_TO_STATUS = {"verified": "measured", "external": "measured",
                      "internal": "trained", "heuristic": "assumed",
                      "unavailable": "pending"}

DDG_SIGN_CONVENTION = "negative_stabilising"   # ddG<0 stabilising (project std)
_DDG_KINDS = {"ddg", "ddg_kcal_mol", "delta_delta_g", "ddg_prediction",
              "binding_ddg", "binding_ddg_kcal_mol"}
_DDG_UNITS = {"kcal/mol", "kcal mol-1", "kcal/mol."}

# Mirrors platform/connectors/models.py FORBIDDEN_LEAKAGE_FIELDS, plus
# spelling variants seen in the wild. Keys are matched after normalisation
# (lowercase, '-'/' ' -> '_').
FORBIDDEN_LEAKAGE_FIELDS = {
    "coding_dna_sequence", "coding_dna", "cds", "cds_sequence",
    "mrna_sequence", "mrna", "native_codons", "codon_sequence_input",
    "codon_sequence", "codons", "ptm_sites", "phosphorylation_sites",
    "neighbour_amino_acid_identities", "neighbor_amino_acid_identities",
    "neighbour_identities", "neighbor_identities",
    "gene_id_as_feature", "native_sequence_as_input",
    "dna_sequence", "genomic_sequence",
}
# Allowed only as a DesignedProtein *output* (models.py DesignedProtein).
_DESIGNED_CODON_FIELD = "designed_codon_sequence"

MESSAGE_TYPES = {
    "ProteinStructure", "ResidueFeatures", "SequenceProbabilities",
    "BindingContext", "MutationEffect", "EnvironmentContext",
    "OmicsContext", "MacroscopicEffect", "DesignedProtein",
}

# Embedded mirror of schemas v1.0.0 (required + property types), used when
# the JSON schema files are not shipped with the app. Keep in sync with
# platform/connectors/models.py; the JSON files win when present.
_BASE_PROPS = {"protein_id": "string", "provenance": "object",
               "schema_version": "string", "message_type": "string"}
_EMBEDDED_SCHEMAS = {
    "ProteinStructure": {"source_kind": "string", "chain_id": "string",
                         "length": "integer", "sequence": ["string", "null"],
                         "mean_plddt": ["number", "null"],
                         "residues": "array",
                         "pdb_text_ref": ["string", "null"],
                         "signal_peptide_trimmed": "boolean"},
    "ResidueFeatures": {"position": "integer", "numbering": "string",
                        "wildtype": ["string", "null"],
                        "plddt": ["number", "null"],
                        "neighbors10": ["integer", "null"],
                        "rsa": ["number", "null"],
                        "secondary_structure": ["string", "null"],
                        "interface": "boolean",
                        "ca_xyz_A": ["array", "null"]},
    "SequenceProbabilities": {"position": "integer",
                              "probabilities": "object",
                              "top_aa": ["string", "null"],
                              "confidence": ["number", "null"],
                              "stratum": ["string", "null"],
                              "abstain": "boolean", "context": "string"},
    "BindingContext": {"ligand_id": ["string", "null"],
                       "ligand_name": ["string", "null"],
                       "condition": "string",
                       "interface_positions": "array",
                       "pocket_shape_score": ["number", "null"],
                       "pocket_chemistry_score": ["number", "null"],
                       "retrieval_auroc_ref": ["string", "null"]},
    "MutationEffect": {"position": "integer", "wildtype": "string",
                       "mutant": "string", "origin": "string",
                       "mpnn_logodds": ["number", "null"],
                       "ddg_kcal_mol": ["number", "null"],
                       "ddg_sign_convention": "string",
                       "function_score": ["number", "null"],
                       "binding_ddg_kcal_mol": ["number", "null"],
                       "neighbors10": ["integer", "null"],
                       "rsa": ["number", "null"]},
    "EnvironmentContext": {"organism": ["string", "null"],
                           "topt_c": ["number", "null"],
                           "temperature_c": ["number", "null"],
                           "ph": ["number", "null"],
                           "compartment": ["string", "null"],
                           "pressure_atm": ["number", "null"],
                           "adapter_lambda": ["number", "null"],
                           "delta_nll": ["number", "null"]},
    "OmicsContext": {"localization": ["string", "null"],
                     "expression_tpm": ["number", "null"],
                     "host_organism": ["string", "null"],
                     "codon_adaptation": ["number", "null"],
                     "pause_sites_preserved": ["string", "null"],
                     "trna_pool_ref": ["string", "null"],
                     "substitute_ratio": ["number", "null"],
                     "discrimination_factor": ["number", "null"],
                     "proofreading_efficiency": ["number", "null"]},
    "MacroscopicEffect": {"position": "integer", "wildtype": "string",
                          "mutant": "string",
                          "aggregation_propensity_delta": ["number", "null"],
                          "exposure": ["number", "null"],
                          "coupled_aggregation_delta": ["number", "null"],
                          "lof_composite": ["number", "null"],
                          "gof_flag": "boolean",
                          "clinical_claim": "boolean"},
    "DesignedProtein": {"design_id": "string",
                        "parent_protein_id": ["string", "null"],
                        "sequence": "string", "design_method": "string",
                        "sampling_temperature": ["number", "null"],
                        "fixed_positions": "array",
                        "native_recovery": ["number", "null"],
                        "mean_confidence": ["number", "null"],
                        "predicted_ddg_vs_parent": ["number", "null"],
                        "codon_design_host": ["string", "null"],
                        "designed_codon_sequence": ["string", "null"],
                        "experimentally_validated": "boolean",
                        "warnings": "array"},
}


class ConnectorRuntimeError(ValueError):
    """Raised by assert_valid / converters when validation fails."""


@dataclass
class ValidationResult:
    ok: bool
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    kind: str = ""                 # prediction kind or message_type
    schema_source: str = ""        # where the spec came from

    def raise_if_bad(self) -> "ValidationResult":
        if not self.ok:
            raise ConnectorRuntimeError(
                f"{self.kind or 'payload'} failed connector validation: "
                + "; ".join(self.errors))
        return self


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def _norm_key(k: Any) -> str:
    return str(k).strip().lower().replace("-", "_").replace(" ", "_")


def _is_number(v: Any) -> bool:
    """True for int/float and NumPy scalars; bool is NOT a number here."""
    if isinstance(v, bool):
        return False
    if isinstance(v, (int, float)):
        return True
    # NumPy scalar duck-type without importing numpy.
    return type(v).__module__ == "numpy" and hasattr(v, "item") \
        and isinstance(v.item(), (int, float)) \
        and not isinstance(v.item(), bool)


def _as_float(v: Any) -> float:
    return float(v.item()) if type(v).__module__ == "numpy" else float(v)


def scan_leakage(obj: Any, message_type: str = "", path: str = "$") -> list:
    """Return leakage error strings for forbidden keys anywhere in obj."""
    errors = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            nk = _norm_key(k)
            if nk == _DESIGNED_CODON_FIELD \
                    and message_type == "DesignedProtein":
                pass  # designer output, not an input -- allowed here only
            elif nk in FORBIDDEN_LEAKAGE_FIELDS:
                errors.append(
                    f"leakage field forbidden at {path}.{k}: coding-sequence "
                    "information must never enter inverse-folding inputs")
            errors.extend(scan_leakage(v, message_type, f"{path}.{k}"))
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            errors.extend(scan_leakage(v, message_type, f"{path}[{i}]"))
    return errors


def _check_probabilities(probs: Any, where: str, errors: list,
                         warnings: list) -> None:
    if not isinstance(probs, dict) or not probs:
        errors.append(f"{where}: probabilities must be a non-empty dict")
        return
    total = 0.0
    for aa, p in probs.items():
        if aa not in AMINO_ACIDS or len(str(aa)) != 1:
            errors.append(f"{where}: probability key {aa!r} is not a "
                          "standard amino acid")
            continue
        if not _is_number(p) or not math.isfinite(_as_float(p)):
            errors.append(f"{where}: p({aa}) is not a finite number")
            continue
        if not 0.0 <= _as_float(p) <= 1.0:
            errors.append(f"{where}: p({aa})={p} outside 0..1")
        total += _as_float(p)
    if abs(total - 1.0) > 1e-3:
        errors.append(f"{where}: probabilities sum to {total:.6f}, not 1 "
                      "(tolerance 1e-3)")


def _check_aa(value: Any, name: str, errors: list) -> None:
    if value is not None and value not in AMINO_ACIDS:
        errors.append(f"{name}={value!r} is not a standard amino acid")


def _check_ddg_label(value: float, label: Any, errors: list) -> None:
    """An interpretation label, if present, must agree with the ddG sign
    under the project convention (negative = stabilising)."""
    if label is None:
        return
    lab = _norm_key(label)
    if lab in ("stabilising", "stabilizing", "stable"):
        if not value < 0:
            errors.append(
                f"ddG label {label!r} contradicts value {value:+.3f} "
                "kcal/mol under negative_stabilising convention "
                "(stabilising requires ddG < 0)")
    elif lab in ("destabilising", "destabilizing", "unstable"):
        if not value > 0:
            errors.append(
                f"ddG label {label!r} contradicts value {value:+.3f} "
                "kcal/mol under negative_stabilising convention "
                "(destabilising requires ddG > 0)")
    elif lab in ("near_neutral", "neutral"):
        if abs(value) > 0.5:   # app.py label threshold
            errors.append(
                f"ddG label {label!r} contradicts |ddG|={abs(value):.3f} "
                "> 0.5 kcal/mol")
    else:
        errors.append(f"unknown ddG interpretation label {label!r}")


# --------------------------------------------------------------------------
# PredictionRecord-like dicts
# --------------------------------------------------------------------------

def validate_prediction_record(payload: Any) -> ValidationResult:
    """Validate a records.PredictionRecord.to_dict()-shaped dict.

    Accepts the dict itself or any object with ``to_dict()``.
    """
    errors, warnings = [], []
    if hasattr(payload, "to_dict") and not isinstance(payload, dict):
        payload = payload.to_dict()
    if not isinstance(payload, dict):
        return ValidationResult(False, ["prediction payload is not a dict"],
                                kind="PredictionRecord",
                                schema_source="records.py")
    kind = str(payload.get("kind") or "")
    if not kind:
        errors.append("kind is required (e.g. 'ddg_kcal_mol')")
    errors.extend(scan_leakage(payload))

    # --- provenance (required) ---
    prov = payload.get("provenance")
    if not isinstance(prov, dict):
        errors.append("provenance is required and must be a dict")
        prov = {}
    if not str(prov.get("source") or "").strip():
        errors.append("provenance.source is required (where did this "
                      "number come from?)")
    status = prov.get("status")
    if status is not None and status not in PROVENANCE_STATUSES:
        errors.append(f"provenance.status {status!r} not in "
                      f"{sorted(PROVENANCE_STATUSES)}")

    # --- evidence category enum ---
    evidence = payload.get("evidence", prov.get("evidence"))
    prov_evidence = prov.get("evidence")
    for name, ev in (("evidence", evidence),
                     ("provenance.evidence", prov_evidence)):
        if ev is not None and str(ev).strip().lower() \
                not in EVIDENCE_CATEGORIES:
            errors.append(f"{name} {ev!r} not in evidence categories "
                          f"{sorted(EVIDENCE_CATEGORIES)}")
    if evidence is None:
        errors.append("evidence category is required (top-level 'evidence' "
                      "or provenance.evidence)")
        evidence = ""
    evidence = str(evidence).strip().lower()
    if prov_evidence is not None \
            and str(prov_evidence).strip().lower() != evidence \
            and evidence != "unavailable":
        errors.append(f"evidence {evidence!r} disagrees with "
                      f"provenance.evidence {prov_evidence!r}")

    # --- availability / value ---
    available = payload.get("available", True)
    if "available" not in payload:
        warnings.append("available missing; assumed True")
    if not isinstance(available, bool):
        errors.append("available must be a bool")
        available = bool(available)
    value = payload.get("value")
    if available:
        if evidence == "unavailable":
            errors.append("available prediction cannot have evidence "
                          "'unavailable'")
        if not _is_number(value):
            errors.append("available prediction requires a numeric value "
                          f"(got {value!r})")
        elif not math.isfinite(_as_float(value)):
            errors.append(f"value {value!r} is not finite (NaN/inf must "
                          "never reach the UI)")
    else:
        if value is not None:
            errors.append("unavailable prediction must have value=None "
                          "(withhold the number, keep the reason)")
        if not str(payload.get("reason") or "").strip():
            errors.append("unavailable prediction requires a reason")
        if evidence != "unavailable":
            errors.append("unavailable prediction must have evidence "
                          "'unavailable'")

    if payload.get("warnings") is not None and not isinstance(
            payload["warnings"], (list, tuple)):
        errors.append("warnings must be a list")
    metadata = payload.get("metadata") or {}
    if not isinstance(metadata, dict):
        errors.append("metadata must be a dict")
        metadata = {}

    # --- ddG sign convention ---
    if _norm_key(kind) in _DDG_KINDS:
        unit = str(payload.get("unit") or "").strip().lower()
        if unit not in _DDG_UNITS:
            errors.append(f"ddG unit must be kcal/mol (got "
                          f"{payload.get('unit')!r})")
        conv = metadata.get("ddg_sign_convention",
                            metadata.get("sign_convention"))
        if conv is not None:
            if _norm_key(conv) == "negative_stabilizing":
                warnings.append("ddg_sign_convention uses US spelling; "
                                "project standard is 'negative_stabilising'")
            elif conv != DDG_SIGN_CONVENTION:
                errors.append(
                    f"ddg_sign_convention {conv!r} != "
                    f"{DDG_SIGN_CONVENTION!r}; convert at the source, "
                    "do not relabel")
        if available and _is_number(value):
            v = _as_float(value)
            for key in ("effect", "interpretation", "label"):
                _check_ddg_label(v, metadata.get(key), errors)
            wt = metadata.get("wildtype") or metadata.get("wt")
            mut = metadata.get("mutant") or metadata.get("mut")
            if wt and mut and wt == mut and abs(v) > 1e-6:
                errors.append(f"wildtype==mutant ({wt}) but ddG={v:+.3f} "
                              "!= 0")

    if isinstance(metadata.get("probabilities"), dict):
        _check_probabilities(metadata["probabilities"],
                             "metadata.probabilities", errors, warnings)

    return ValidationResult(not errors, errors, warnings, kind=kind,
                            schema_source="records.py+connector_runtime")


# --------------------------------------------------------------------------
# Connector payloads (platform/connectors schemas v1.0.0)
# --------------------------------------------------------------------------

def _schema_dir(explicit: Optional[str] = None) -> Optional[str]:
    if explicit:  # explicit dir is authoritative (tests use this to force
        return explicit if os.path.isdir(explicit) else None
    candidates = []
    if os.environ.get("PROTEIN_CONNECTOR_SCHEMA_DIR"):
        candidates.append(os.environ["PROTEIN_CONNECTOR_SCHEMA_DIR"])
    here = os.path.dirname(os.path.abspath(__file__))
    candidates.append(os.path.join(here, "..", "platform", "connectors",
                                   "schemas"))
    candidates.append(os.path.join(here, "platform", "connectors",
                                   "schemas"))
    for c in candidates:
        if c and os.path.isdir(c):
            return os.path.normpath(c)
    return None


def _type_ok(value: Any, types: Any) -> bool:
    if isinstance(types, str):
        types = [types]
    for t in types:
        if t == "null" and value is None:
            return True
        if t == "string" and isinstance(value, str):
            return True
        if t == "boolean" and isinstance(value, bool):
            return True
        if t == "integer" and isinstance(value, int) \
                and not isinstance(value, bool):
            return True
        if t == "number" and _is_number(value) \
                and math.isfinite(_as_float(value)):
            return True
        if t == "object" and isinstance(value, dict):
            return True
        if t == "array" and isinstance(value, (list, tuple)):
            return True
    return False


def _validate_against_json_schema(payload: dict, schema: dict,
                                  errors: list) -> None:
    """Mini-validator for the subset used by platform/connectors/schemas."""
    for req in schema.get("required", []):
        if req not in payload:
            errors.append(f"missing required field {req!r}")
    for name, spec in (schema.get("properties") or {}).items():
        if name not in payload:
            continue
        v = payload[name]
        if "const" in spec and v != spec["const"]:
            errors.append(f"{name}={v!r} != schema const {spec['const']!r}")
        if "enum" in spec and v not in spec["enum"]:
            errors.append(f"{name}={v!r} not in enum {spec['enum']}")
        if "type" in spec and not _type_ok(v, spec["type"]):
            errors.append(f"{name}={v!r} does not match type "
                          f"{spec['type']}")
        if spec.get("type") == "object" and isinstance(v, dict):
            _validate_against_json_schema(v, spec, errors)
    for alt in (schema.get("not") or {}).get("anyOf", []):
        for req in alt.get("required", []):
            if req in payload:
                errors.append(f"forbidden field present: {req!r} "
                              "(schema 'not' clause)")


def _validate_embedded(payload: dict, message_type: str,
                       errors: list) -> None:
    for req in ("protein_id", "provenance", "schema_version",
                "message_type"):
        if req not in payload:
            errors.append(f"missing required field {req!r}")
    props = dict(_BASE_PROPS)
    props.update(_EMBEDDED_SCHEMAS.get(message_type, {}))
    for name, types in props.items():
        if name in payload and not _type_ok(payload[name], types):
            errors.append(f"{name}={payload[name]!r} does not match type "
                          f"{types}")


def validate_connector_payload(payload: Any,
                               schema_dir: Optional[str] = None
                               ) -> ValidationResult:
    """Validate a platform/connectors message dict (schema v1.0.0)."""
    errors, warnings = [], []
    if hasattr(payload, "to_dict") and not isinstance(payload, dict):
        payload = payload.to_dict()
    if not isinstance(payload, dict):
        return ValidationResult(False, ["connector payload is not a dict"],
                                schema_source="embedded_v" + SCHEMA_VERSION)
    message_type = str(payload.get("message_type") or "")
    errors.extend(scan_leakage(payload, message_type=message_type))
    if message_type not in MESSAGE_TYPES:
        errors.append(f"unknown message_type {message_type!r}; expected "
                      f"one of {sorted(MESSAGE_TYPES)}")
        return ValidationResult(False, errors, warnings, kind=message_type,
                                schema_source="embedded_v" + SCHEMA_VERSION)
    if payload.get("schema_version") != SCHEMA_VERSION:
        errors.append(f"schema_version {payload.get('schema_version')!r} "
                      f"!= supported {SCHEMA_VERSION!r}; migrate, do not "
                      "silently accept")
    if not str(payload.get("protein_id") or "").strip():
        errors.append("protein_id is required")
    prov = payload.get("provenance")
    if not isinstance(prov, dict):
        errors.append("provenance is required and must be a dict")
        prov = {}
    if not str(prov.get("source") or "").strip():
        errors.append("provenance.source is required")
    if prov.get("status") not in PROVENANCE_STATUSES:
        errors.append(f"provenance.status {prov.get('status')!r} not in "
                      f"{sorted(PROVENANCE_STATUSES)}")
    ev = prov.get("evidence")
    if ev is not None and str(ev).strip().lower() \
            not in EVIDENCE_CATEGORIES:
        errors.append(f"provenance.evidence {ev!r} not in evidence "
                      f"categories {sorted(EVIDENCE_CATEGORIES)}")

    # Structural schema check: JSON files when reachable, else embedded.
    sdir = _schema_dir(schema_dir)
    schema_source = "embedded_v" + SCHEMA_VERSION
    schema = None
    if sdir:
        path = os.path.join(sdir, f"{message_type}.schema.json")
        if os.path.isfile(path):
            try:
                with open(path, encoding="utf-8") as fh:
                    schema = json.load(fh)
                schema_source = f"json_schema:{sdir}"
            except (OSError, ValueError) as exc:
                warnings.append(f"could not load {path} ({exc}); "
                                "used embedded schema")
    if schema is not None:
        _validate_against_json_schema(payload, schema, errors)
    else:
        _validate_embedded(payload, message_type, errors)

    # Field-level rules mirrored from platform/connectors/models.py.
    if message_type == "MutationEffect":
        _check_aa(payload.get("wildtype"), "wildtype", errors)
        _check_aa(payload.get("mutant"), "mutant", errors)
        if payload.get("ddg_sign_convention", DDG_SIGN_CONVENTION) \
                != DDG_SIGN_CONVENTION:
            errors.append("ddg_sign_convention must be "
                          "'negative_stabilising'; convert at source")
        if payload.get("origin", "dna_mutation") not in (
                "dna_mutation", "mistranslation"):
            errors.append(f"bad mutation origin "
                          f"{payload.get('origin')!r}")
        ddg = payload.get("ddg_kcal_mol")
        if ddg is not None and _is_number(ddg):
            _check_ddg_label(_as_float(ddg), payload.get("effect"), errors)
            if payload.get("wildtype") == payload.get("mutant") \
                    and abs(_as_float(ddg)) > 1e-6:
                errors.append("wildtype==mutant but ddg_kcal_mol != 0")
    elif message_type == "SequenceProbabilities":
        _check_probabilities(payload.get("probabilities"),
                             "probabilities", errors, warnings)
        probs = payload.get("probabilities") or {}
        top = payload.get("top_aa")
        _check_aa(top, "top_aa", errors)
        if top and probs and _is_number(probs.get(top)):
            best = max(probs, key=lambda a: _as_float(probs[a])
                       if _is_number(probs[a]) else -1.0)
            if best != top:
                warnings.append(f"top_aa {top!r} is not the argmax "
                                f"({best!r}) of probabilities")
        conf = payload.get("confidence")
        if conf is not None and _is_number(conf) \
                and not 0.0 <= _as_float(conf) <= 1.0:
            errors.append("confidence outside 0..1")
    elif message_type == "ResidueFeatures":
        if isinstance(payload.get("position"), int) \
                and payload["position"] < 1:
            errors.append("position is 1-based")
        _check_aa(payload.get("wildtype"), "wildtype", errors)
        for name, lo, hi in (("plddt", 0, 100), ("rsa", 0, 1.5)):
            v = payload.get(name)
            if v is not None and _is_number(v) \
                    and not lo <= _as_float(v) <= hi:
                errors.append(f"{name} outside {lo}..{hi}")
        if payload.get("neighbors10") is not None \
                and _is_number(payload["neighbors10"]) \
                and _as_float(payload["neighbors10"]) < 0:
            errors.append("neighbors10 negative")
    elif message_type == "ProteinStructure":
        seq, length = payload.get("sequence"), payload.get("length") or 0
        if seq:
            bad = set(seq) - set(AMINO_ACIDS + "XU")
            if bad:
                errors.append(f"sequence has invalid residues {sorted(bad)}")
            if length and len(seq) != length:
                errors.append("sequence length != length")
        for i, r in enumerate(payload.get("residues") or []):
            sub = validate_connector_payload(r, schema_dir=schema_dir)
            errors.extend(f"residues[{i}]: {e}" for e in sub.errors)
    elif message_type == "EnvironmentContext":
        if payload.get("ph") is not None \
                and payload.get("compartment") == "cytosol":
            errors.append("external pH must not be applied to cytosolic "
                          "proteins (pH homeostasis); compartment-gate it")
        lam = payload.get("adapter_lambda")
        if lam is not None and _is_number(lam) \
                and not 0.0 <= _as_float(lam) <= 1.0:
            errors.append("adapter_lambda outside 0..1")
    elif message_type == "OmicsContext":
        pe = payload.get("proofreading_efficiency")
        if pe is not None and _is_number(pe) \
                and not 0.0 <= _as_float(pe) <= 1.0:
            errors.append("proofreading_efficiency outside 0..1")
        if payload.get("expression_tpm") is not None \
                and _is_number(payload["expression_tpm"]) \
                and _as_float(payload["expression_tpm"]) < 0:
            errors.append("expression_tpm negative")
    elif message_type == "MacroscopicEffect":
        _check_aa(payload.get("wildtype"), "wildtype", errors)
        _check_aa(payload.get("mutant"), "mutant", errors)
        if payload.get("clinical_claim"):
            errors.append("L6 is not a clinical predictor; "
                          "clinical_claim must be False")
    elif message_type == "DesignedProtein":
        if not str(payload.get("design_id") or "").strip():
            errors.append("design_id is required")
        seq = payload.get("sequence") or ""
        if not seq or set(seq) - set(AMINO_ACIDS):
            errors.append("designed sequence must be standard amino acids")
        nr = payload.get("native_recovery")
        if nr is not None and _is_number(nr) \
                and not 0.0 <= _as_float(nr) <= 1.0:
            errors.append("native_recovery outside 0..1")
    elif message_type == "BindingContext":
        if payload.get("condition", "ligand_on") not in (
                "ligand_on", "ligand_off", "ligand_shuffled"):
            errors.append(f"bad binding condition "
                          f"{payload.get('condition')!r}")

    return ValidationResult(not errors, errors, warnings,
                            kind=message_type, schema_source=schema_source)


def validate_any(payload: Any,
                 schema_dir: Optional[str] = None) -> ValidationResult:
    """Dispatch on shape: message_type -> connector, kind -> prediction."""
    d = payload.to_dict() if hasattr(payload, "to_dict") \
        and not isinstance(payload, dict) else payload
    if isinstance(d, dict) and d.get("message_type"):
        return validate_connector_payload(d, schema_dir=schema_dir)
    return validate_prediction_record(d)


def validate_batch(payloads: Iterable[Any],
                   schema_dir: Optional[str] = None) -> list:
    return [validate_any(p, schema_dir=schema_dir) for p in payloads]


def assert_valid(payload: Any,
                 schema_dir: Optional[str] = None) -> ValidationResult:
    """Validate and raise ConnectorRuntimeError on any error."""
    return validate_any(payload, schema_dir=schema_dir).raise_if_bad()


# --------------------------------------------------------------------------
# Converters (records.py shape -> connector shape), validated on the way out
# --------------------------------------------------------------------------

def prediction_record_to_mutation_effect(
        pred: Any, protein_id: str, position: int, wildtype: str,
        mutant: str, neighbors10: Optional[int] = None,
        rsa: Optional[float] = None,
        mpnn_logodds: Optional[float] = None,
        origin: str = "dna_mutation") -> dict:
    """Turn a ddG PredictionRecord dict into a MutationEffect payload.

    An unavailable prediction becomes ddg_kcal_mol=None with status
    'pending' and the reason in provenance.notes -- never a fake number.
    """
    res = validate_prediction_record(pred)
    res.raise_if_bad()
    d = pred.to_dict() if hasattr(pred, "to_dict") \
        and not isinstance(pred, dict) else pred
    if _norm_key(d.get("kind")) not in _DDG_KINDS:
        raise ConnectorRuntimeError(
            f"kind {d.get('kind')!r} is not a ddG prediction; cannot "
            "convert to MutationEffect")
    prov = d.get("provenance") or {}
    evidence = str(d.get("evidence") or prov.get("evidence")
                   or "unavailable").lower()
    payload = {
        "protein_id": protein_id,
        "provenance": {
            "source": prov.get("source") or "protein platform core",
            "status": EVIDENCE_TO_STATUS.get(evidence, "pending"),
            "model": (d.get("metadata") or {}).get("model")
                     or prov.get("method") or None,
            "dataset": (d.get("metadata") or {}).get("dataset"),
            "dataset_size": (d.get("metadata") or {}).get("dataset_size"),
            "licence": None,
            "notes": d.get("reason") or None,
        },
        "schema_version": SCHEMA_VERSION,
        "message_type": "MutationEffect",
        "position": int(position), "wildtype": wildtype, "mutant": mutant,
        "origin": origin, "mpnn_logodds": mpnn_logodds,
        "ddg_kcal_mol": (_as_float(d["value"])
                         if d.get("available", True) else None),
        "ddg_sign_convention": DDG_SIGN_CONVENTION,
        "function_score": None, "binding_ddg_kcal_mol": None,
        "neighbors10": neighbors10, "rsa": rsa,
    }
    assert_valid(payload)
    return payload


def probabilities_to_sequence_probabilities(
        probabilities: dict, protein_id: str, position: int,
        source: str, status: str = "trained", model: Optional[str] = None,
        confidence: Optional[float] = None, stratum: Optional[str] = None,
        context: str = "shape_only") -> dict:
    """Build + validate a SequenceProbabilities connector payload."""
    probs = {aa: _as_float(p) for aa, p in probabilities.items()}
    payload = {
        "protein_id": protein_id,
        "provenance": {"source": source, "status": status, "model": model,
                       "dataset": None, "dataset_size": None,
                       "licence": None, "notes": None},
        "schema_version": SCHEMA_VERSION,
        "message_type": "SequenceProbabilities",
        "position": int(position), "probabilities": probs,
        "top_aa": max(probs, key=probs.get) if probs else None,
        "confidence": confidence, "stratum": stratum, "abstain": False,
        "context": context,
    }
    assert_valid(payload)
    return payload
