"""Seven-layer protein inverse-folding platform — Streamlit.

Multi-protein generalized input workspace (phases 1-3 integration):
curated library (ProteinMPNN probs precomputed, probs_source=
"proteinmpnn") + UniProt name/gene/organism search with explicit
disambiguation + direct UniProt / PDB-ID (RCSB) / AlphaFold accessions +
upload (.pdb/.ent/.cif/.mmcif/.fasta/.fa/.faa/.txt via
protein_core.load_input_bytes) + pasted sequence/FASTA. Live/uploaded
structures use Apon's own GNN (probs_source="own_gnn"); the L3 ΔΔG head
is only ever called through protein_core.predict_ddg_checked /
additive_ddg_checked, which withhold ΔΔG for non-ProteinMPNN log-odds.
Sequence-only input is shown as a record with stats — no structure is
predicted for an arbitrary sequence. Design studio for new sequences.
Run: streamlit run app.py
"""
import hashlib, json, math, os, re
from collections import Counter
import pandas  # fully initialise before plotly validators touch it (py3.14/pandas3)
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import protein_core as pc
import connector_runtime as cr
import design_engine as de
import failure_isolation as fi
from gnn_v4_inference import gnn_v4_probs
from layer_heads import macro_score, function_score, binding_score
from pymol_export import build_pml

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
LIB = os.path.join(ASSETS, "library")
CORE, MID, SURF, CAT = "#2456d6", "#0aa6a6", "#f5820b", "#e02318"
AA = pc.AA
NAMES = dict(zip(AA, "Ala Cys Asp Glu Phe Gly His Ile Lys Leu Met Asn Pro Gln Arg Ser Thr Val Trp Tyr".split()))
# Standard 20 only: pc.AA3 also maps MSE/SEC/PYL, which would overwrite
# MET/CYS/LYS in a naive inversion (residue titles showed PYL for Lys).
AA3 = {a: NAMES[a].upper() for a in AA}
MAX_LEN = 1500

st.set_page_config(page_title="Protein Inverse-Folding Platform", page_icon="🧬", layout="wide")
st.markdown("""
<style>
/* Forced light, high-contrast theme — readable in any viewer theme */
:root{color-scheme:light}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"],
[data-testid="stHeader"],section[data-testid="stSidebar"]{
 background:#f7f8fa !important;color:#111827 !important}
.stApp *{color:#111827}
html,body,[data-testid="stMarkdownContainer"]{font-size:18px;line-height:1.55}
h1{font-size:2.4rem !important;color:#0b1e3f !important;line-height:1.2}
h2{font-size:1.9rem !important;color:#0b1e3f !important;margin-top:1.2em}
h3{font-size:1.35rem !important;color:#0b1e3f !important}
[data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] span{color:#111827 !important;font-size:1.05rem}
[data-testid="stCaptionContainer"],[data-testid="stCaptionContainer"] p{
 color:#263238 !important;font-size:1rem !important;font-weight:500}
[data-testid="stMetric"]{background:#ffffff;border:1px solid #c9d4e3;border-radius:14px;
 padding:14px 16px;box-shadow:0 6px 18px rgba(20,30,60,.12)}
[data-testid="stMetricLabel"],[data-testid="stMetricLabel"] p{
 color:#263238 !important;font-size:1rem !important;font-weight:700}
[data-testid="stMetricValue"],[data-testid="stMetricValue"] div{
 color:#0b1e3f !important;font-size:1.9rem !important;font-weight:800}
[data-testid="stMetricDelta"],[data-testid="stMetricDelta"] div{
 color:#1746a6 !important;font-size:1rem !important;font-weight:600}
[data-testid="stWidgetLabel"],[data-testid="stWidgetLabel"] p,
[data-testid="stRadio"] label,[data-testid="stRadio"] label p,
[data-testid="stSlider"] label,[data-testid="stSelectbox"] label{
 color:#111827 !important;font-size:1.1rem !important;font-weight:700}
[data-testid="stSelectbox"] div[data-baseweb="select"]>div{
 background:#ffffff !important;color:#111827 !important;border-color:#8fa3bd !important}
[data-testid="stSlider"] [data-testid="stTickBar"]{color:#263238 !important}
.hero{background:#ffffff;border:1px solid #c9d4e3;border-radius:18px;padding:24px 28px;
 box-shadow:0 18px 40px rgba(20,30,60,.18);margin-bottom:16px}
.hero p{font-size:1.15rem}
.card{background:#ffffff;border:1px solid #c9d4e3;border-radius:14px;padding:18px 20px;
 box-shadow:0 8px 22px rgba(20,30,60,.10);height:100%}
.card p{font-size:1.05rem}
.badge{display:inline-block;padding:3px 12px;border-radius:999px;font-size:13px;font-weight:800}
.trained{background:#c9f0d8;color:#064e2b !important}.proto{background:#ffe9a8;color:#6b4400 !important}
.null{background:#dde3ea;color:#263238 !important}.done{background:#c7dbff;color:#0f357f !important}
.seqbox{background:#ffffff;border:1px solid #c9d4e3;border-radius:14px;padding:14px 18px;
 box-shadow:0 8px 22px rgba(20,30,60,.10);overflow-x:auto}
.seqrow{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:17px;
 white-space:nowrap;line-height:1.9;color:#111827}
.seqnum{color:#52657d;font-weight:700}
.res{padding:1px 2px;border-radius:4px}
.res.sel{background:#ffd400;outline:2px solid #111827;font-weight:900;color:#111827}
.res.cat{color:#c21807;font-weight:900;text-decoration:underline}
.prov{background:#ffffff;border:1px solid #c9d4e3;border-radius:14px;padding:16px 18px;
 box-shadow:0 8px 22px rgba(20,30,60,.10);height:100%}
.prov h3{margin-top:0}
.prov p{font-size:.98rem;margin:.35em 0}
.ev{display:inline-block;padding:3px 12px;border-radius:999px;font-size:13px;font-weight:800;color:#ffffff !important}
</style>""", unsafe_allow_html=True)

def ddg_prediction(P, wt, mut, log_odds, burial, selected=None):
    """Single ΔΔG path for the whole UI: protein_core.predict_ddg_checked
    with the protein's tagged probs_source ("proteinmpnn" library /
    "own_gnn" live+upload). Returns a PredictionRecord — unavailable
    (value None, reason set) for non-ProteinMPNN log-odds, never a
    silently computed number. ΔΔG<0 stabilising; held-out ρ=0.744 (MLP v2; ridge ρ=0.700 fallback)."""
    res = fi.safe_load("ddg_prediction", lambda: pc.predict_ddg_checked(
        wt, mut, log_odds, float(burial),
        log_odds_source=P.get("probs_source", "unknown"),
        seq=P.get("seq"), cas=P.get("ca"), probs=P.get("probs"),
        pos_index=selected))
    if not res.ok:
        from records import PredictionRecord
        return PredictionRecord.unavailable(
            "ddg_kcal_mol", f"ΔΔG computation failed safely: {res.message}",
            unit="kcal/mol")
    pred = res.value
    check = cr.validate_prediction_record(pred.to_dict())
    if not check.ok:
        from records import PredictionRecord
        return PredictionRecord.unavailable(
            "ddg_kcal_mol",
            "ΔΔG withheld: prediction record failed connector validation "
            f"({'; '.join(check.errors[:3])})", unit="kcal/mol")
    return pred


@st.cache_data
def library_index():
    return json.load(open(os.path.join(LIB, "index.json")))


@st.cache_data(max_entries=8)
def load_library(accession):
    meta = next(m for m in library_index() if m["accession"] == accession)
    with np.load(os.path.join(LIB, meta["file"])) as z:
        d = {k: z[k] for k in z.files}
    return dict(name=meta["name"], accession=accession, organism=meta["organism"],
                note=meta["note"], seq=meta["sequence"], nums=d["nums"],
                ca=d["ca"].astype(float), atoms=d["atoms"].astype(float),
                atom_res=d["atom_res"], atom_el=None, atom_name=None,
                probs=d["probs"].astype(float),
                plddt=d["plddt"].astype(float), neigh=d["neigh"],
                mesh=(d["verts"], d["faces"], d["colors"], d["residue_idx"]),
                mesh_method="marching-cubes molecular surface (precomputed)",
                catalytic=meta.get("catalytic", []), recovery=meta["recovery"],
                designs=meta.get("designs", []),
                aa3=[AA3.get(a, "UNK") for a in meta["sequence"]],
                source_kind="library", probs_source="proteinmpnn",
                probs_source_label=("ProteinMPNN vanilla v_48_020 unconditional "
                                    "(precomputed)"),
                ddg_available=True,
                confidence_source="pLDDT", confidence_kind="AlphaFold pLDDT",
                pdb_text=None, structure_text=None,
                structure_filename=f"{accession}.pdb",
                structure_mime="chemical/x-pdb", download_note="",
                backbone=None, chains=["A"], chain="A",
                residue_chains=["A"] * len(meta["sequence"]),
                ligands=[], interface=[], warnings=[], quality=None,
                quality_lines=[],
                provenance=dict(source="AlphaFold DB + ProteinMPNN (library assets)",
                                source_id=accession,
                                method="precomputed library asset",
                                evidence="external"),
                evidence="external",
                source="Library · AlphaFold structure + ProteinMPNN unconditional probabilities (precomputed)")


# ---------------- generalized input workspace helpers ----------------
# probs_source tags are exact machine tags, not prose: "proteinmpnn" only
# for library precomputed probabilities, "own_gnn" for every live/uploaded
# structure. The ΔΔG guard (ddg_allowed + pc.predict_ddg_checked) keys off
# these tags; probs_source_label is the human-readable version.
CONFIDENCE_KINDS = {"pLDDT": "AlphaFold pLDDT",
                    "B-factor": "B-factor (experimental)",
                    "unknown": "B-factor column (source unknown)"}
UNIPROT_ACCESSION_RE = re.compile(
    r"^(?:[OPQ][0-9][A-Z0-9]{3}[0-9]"
    r"|[A-NR-Z][0-9](?:[A-Z][A-Z0-9]{2}[0-9]){1,2})(?:-\d+)?$")


def confidence_kind_for(confidence_source):
    return CONFIDENCE_KINDS.get(confidence_source or "unknown",
                                CONFIDENCE_KINDS["unknown"])


def _ligands_for_pocket(legacy_ligands, cap=50):
    """Core ligand dicts (with coordinates) -> pocket-view format.
    Waters excluded (pocket around waters is meaningless); metals/ions and
    ligands kept. Empty for AlphaFold models, which carry no ligands."""
    out = []
    for lig in legacy_ligands or []:
        if lig.get("kind") == "water" or not lig.get("atoms"):
            continue
        out.append(dict(name=lig["resname"], chain=lig.get("chain", ""),
                        num=lig.get("resnum"), kind=lig.get("kind", "ligand"),
                        atoms=np.array(lig["atoms"], dtype=float),
                        atom_el=lig.get("atom_el") or ["C"] * len(lig["atoms"]),
                        atom_name=lig.get("atom_name") or [""] * len(lig["atoms"])))
        if len(out) >= cap:
            break
    return out


def _subset_legacy(parsed, lo, hi):
    """Residue-range subset of a legacy dict (any format: PDB/mmCIF/upload/
    fetched), rebuilding atom arrays and neighbour counts. Display residue
    numbers (nums) are preserved, not renumbered."""
    if not lo and not hi:
        return parsed
    keep = [i for i, n in enumerate(parsed["nums"])
            if (not lo or n >= lo) and (not hi or n <= hi)]
    if len(keep) < 10:
        raise ValueError("Residue range leaves fewer than 10 residues.")
    if len(keep) == len(parsed["seq"]):
        return parsed
    keep_set = set(keep)
    remap = {old: new for new, old in enumerate(keep)}
    atom_idx = [k for k, r in enumerate(parsed["atom_res"]) if int(r) in keep_set]
    ca = parsed["ca"][keep]
    d = np.linalg.norm(ca[:, None] - ca[None], axis=2)
    neigh = ((d < 10) & (np.abs(np.arange(len(keep))[:, None]
                                - np.arange(len(keep))[None]) > 1)).sum(1)
    out = dict(parsed)
    out.update(
        seq="".join(parsed["seq"][i] for i in keep),
        aa3=[parsed["aa3"][i] for i in keep],
        nums=parsed["nums"][keep],
        insertion_codes=[parsed["insertion_codes"][i] for i in keep],
        ca=ca, backbone=parsed["backbone"][keep],
        atoms=parsed["atoms"][atom_idx],
        atom_res=np.array([remap[int(parsed["atom_res"][k])] for k in atom_idx]),
        atom_el=[parsed["atom_el"][k] for k in atom_idx],
        atom_name=[parsed["atom_name"][k] for k in atom_idx],
        plddt=parsed["plddt"][keep], neigh=neigh)
    out["warnings"] = list(parsed.get("warnings", [])) + [
        f"Residue range {lo or 'start'}–{hi or 'end'} applied: showing "
        f"{len(keep)} of {len(parsed['seq'])} residues of chain "
        f"{parsed['chain']} (display numbers preserved)."]
    return out


def build_P_from_legacy(parsed, *, name, accession, organism="", note="",
                        source="", source_kind="live", structure_text=None,
                        structure_filename=None, structure_mime="chemical/x-pdb",
                        download_note="", extra_warnings=(), quality_lines=()):
    """Legacy dict -> platform protein dict P, with own-GNN probabilities
    (tagged probs_source="own_gnn", so ΔΔG is withheld by the checked
    core path), surface mesh, ligands for the pocket view, and the
    record's warnings / quality / provenance carried through."""
    if len(parsed["seq"]) > MAX_LEN:
        raise ValueError(
            f"Protein has {len(parsed['seq'])} residues — platform cap is "
            f"{MAX_LEN} for interactive surface/prediction. Use the "
            "residue-range boxes to load a domain (e.g. 1–800) instead.")
    probs = gnn_v4_probs(parsed)  # Round-6 v4: v3 encoder TTA + AR decoder, NumPy parity-verified
    verts, faces, colors, v_res, method = pc.surface_mesh(parsed)
    pred = "".join(AA[i] for i in probs.argmax(1))
    recovery = float(np.mean([a == b for a, b in zip(pred, parsed["seq"])]))
    provenance = parsed.get("provenance") or {}
    return dict(
        name=name, accession=accession, organism=organism, note=note,
        seq=parsed["seq"], aa3=parsed.get("aa3"), nums=parsed["nums"],
        ca=parsed["ca"], atoms=parsed["atoms"], atom_res=parsed["atom_res"],
        atom_el=parsed.get("atom_el"), atom_name=parsed.get("atom_name"),
        probs=probs, plddt=parsed["plddt"], neigh=parsed["neigh"],
        mesh=(verts, faces, colors, v_res), mesh_method=method,
        catalytic=[], recovery=recovery, designs=[],
        chains=parsed["chains"], chain=parsed["chain"], source=source,
        source_kind=source_kind,
        probs_source="own_gnn",
        probs_source_label="Apon GNN (own model, NumPy inference)",
        ddg_available=False,
        confidence_source=parsed.get("confidence_source", "unknown"),
        confidence_kind=confidence_kind_for(parsed.get("confidence_source")),
        pdb_text=structure_text, structure_text=structure_text,
        structure_filename=structure_filename or f"{accession}.pdb",
        structure_mime=structure_mime, download_note=download_note,
        backbone=parsed.get("backbone"),
        residue_chains=[parsed["chain"]] * len(parsed["seq"]),
        ligands=_ligands_for_pocket(parsed.get("ligands")),
        interface=[],
        warnings=list(extra_warnings) + list(parsed.get("warnings", [])),
        quality=parsed.get("quality"), quality_lines=list(quality_lines),
        provenance=provenance,
        evidence=provenance.get("evidence", "external"))


def process_structure_record(record, chain=None, lo=None, hi=None, **meta):
    """StructureRecord -> P via to_legacy_dict(chain) + range subset."""
    parsed = record.to_legacy_dict(chain=chain)
    quality_lines = [ln for ln in record.quality_report().summary_lines()
                     if not ln.startswith("warning:")]
    parsed = _subset_legacy(parsed, lo, hi)
    return build_P_from_legacy(parsed, quality_lines=quality_lines, **meta)


def cached_P(key, builder):
    """Session-state cache for built proteins: GNN + surface are computed
    once per (identity, chain, range), not on every Streamlit rerun."""
    cache = st.session_state.setdefault("_p_cache", {})
    if key not in cache:
        with st.spinner("Building surface + predicting amino acids…"):
            cache[key] = builder()
        while len(cache) > 4:  # bound session memory (Phase 7 profile)
            cache.pop(next(iter(cache)))
    return cache[key]


def write_pdb_text(P):
    """Reconstructed PDB from parsed coordinates (selected chain/range,
    ligands included as HETATM). Used when the core fetcher returned a
    record without raw file text; labelled as reconstructed in the UI."""
    lines = [f"REMARK   1 Reconstructed by Protein Inverse-Folding Platform "
             f"from parsed coordinates (chain {P['chain']}, "
             f"{len(P['seq'])} residues). Original file may contain more."]
    serial = 0
    aa3 = P.get("aa3") or [AA3.get(a, "UNK") for a in P["seq"]]
    for k, (xyz, r) in enumerate(zip(P["atoms"], P["atom_res"])):
        r = int(r)
        serial += 1
        name = (P["atom_name"][k] if P.get("atom_name") else "CA")
        el = (P["atom_el"][k] if P.get("atom_el") else "C")
        lines.append(
            f"ATOM  {serial:5d} {name:^4s} {aa3[r]:>3s} {P['chain']}"
            f"{int(P['nums'][r]):4d}    {xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}"
            f"  1.00{float(P['plddt'][r]):6.2f}          {el:>2s}")
    for g in P.get("ligands", []):
        for k, xyz in enumerate(g["atoms"]):
            serial += 1
            name = g["atom_name"][k] if k < len(g["atom_name"]) else "C"
            el = g["atom_el"][k] if k < len(g["atom_el"]) else "C"
            lines.append(
                f"HETATM{serial:5d} {name:^4s} {g['name']:>3s} "
                f"{g.get('chain') or 'A'}{int(g.get('num') or 1):4d}    "
                f"{xyz[0]:8.3f}{xyz[1]:8.3f}{xyz[2]:8.3f}"
                f"  1.00  0.00          {el:>2s}")
    lines.append("END")
    return "\n".join(lines) + "\n"


def render_warnings(warnings, title="Warnings — nothing was silently dropped"):
    warnings = [w for w in (warnings or []) if w]
    if warnings:
        st.warning(title + ":\n\n" + "\n".join(f"- {w}" for w in warnings))


def sequence_stats(record):
    seq = record.sequence or ""
    counts = Counter(seq)
    n = len(seq) or 1
    ambiguous = sum(counts[c] for c in "XBZJUO")
    return dict(
        length=len(seq), counts=counts, ambiguous=ambiguous,
        hydrophobic_pct=100.0 * sum(counts[c] for c in "AVILMFWY") / n,
        aromatic_pct=100.0 * sum(counts[c] for c in "FWY") / n,
        # heuristic only: K/R +1, H +0.1, D/E -1 at pH 7, termini ignored
        net_charge_ph7=(counts["K"] + counts["R"] + 0.1 * counts["H"]
                        - counts["D"] - counts["E"]))


def render_protein_record(record, key_prefix):
    """Show a sequence-only ProteinRecord with stats and provenance.
    Returns the accession if the user clicked 'fetch AlphaFold', else None.
    Arbitrary sequences get an honest no-prediction explanation — this
    platform does not fold sequences."""
    st.subheader("Sequence record")
    title = record.name or record.accession or "Unnamed sequence"
    st.markdown(f"**{title}**"
                + (f" · accession **{record.accession}**" if record.accession else "")
                + (f" · gene **{record.gene}**" if record.gene else "")
                + (f" · {record.organism}" if record.organism else "")
                + (f" · entry {record.entry_id}" if record.entry_id else "")
                + (" · reviewed (Swiss-Prot)" if record.reviewed else ""))
    prov = record.provenance
    st.caption(f"Provenance: {prov.source}"
               + (f" ({prov.source_id})" if prov.source_id else "")
               + f" · evidence: **{prov.evidence.value}**"
               + (f" · {prov.url}" if prov.url else ""))
    render_warnings(record.warnings, "Sequence validation warnings")
    stats = sequence_stats(record)
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Length", f"{stats['length']} aa")
    s2.metric("Ambiguous residues (X/B/Z/J/U/O)", stats["ambiguous"])
    s3.metric("Hydrophobic (AVILMFWY)", f"{stats['hydrophobic_pct']:.1f}%")
    s4.metric("Approx. net charge pH 7 (heuristic)",
              f"{stats['net_charge_ph7']:+.1f}")
    st.caption(f"Aromatic (FWY) {stats['aromatic_pct']:.1f}%. Composition "
               "below is counted directly from the sequence; net charge is "
               "a rough heuristic (K/R +1, H +0.1, D/E −1, termini and "
               "pKa shifts ignored), not a measured property.")
    comp = [dict(amino_acid=f"{a} ({NAMES.get(a, 'ambiguous')})",
                 count=stats["counts"].get(a, 0),
                 percent=round(100.0 * stats["counts"].get(a, 0)
                               / max(stats["length"], 1), 2))
            for a in AA + "XBZJUO" if stats["counts"].get(a, 0)]
    st.dataframe(comp, width="stretch")
    st.code("\n".join(record.sequence[i:i + 60]
                      for i in range(0, len(record.sequence), 60)),
            language=None)
    acc = (record.accession or "").strip().upper()
    if UNIPROT_ACCESSION_RE.match(acc):
        st.info(f"The header carries UniProt accession **{acc}**, so an "
                "AlphaFold DB model may exist for it. Fetching it loads "
                "that predicted structure (pLDDT-labelled) into the "
                "workspace below; it does not fold this exact sequence — "
                "if your sequence differs from the UniProt entry, the "
                "model is for the entry, not your variant.")
        if st.button(f"Fetch AlphaFold structure for {acc}",
                     key=f"{key_prefix}_af_fetch"):
            return acc
    else:
        st.warning(
            "No structure is shown because this platform does **not** "
            "predict structures for arbitrary sequences, and the header "
            "carries no UniProt accession to look up in AlphaFold DB. "
            "To explore this protein in 3D: search it by name/gene/"
            "organism in the Search mode and pick the right UniProt "
            "candidate, upload a PDB/mmCIF structure file, or fold it "
            "with an external tool (AlphaFold/ESMFold) and upload the "
            "result. Sequence stats above are all that can be honestly "
            "computed from sequence alone here.")
    return None


def render_quality_provenance(P):
    """Structural quality report + warnings + provenance/evidence labels,
    shown after every load (library included, with its limits stated)."""
    with st.expander("Structural quality, warnings & provenance",
                     expanded=bool(P.get("warnings"))):
        prov = P.get("provenance") or {}
        rows = [
            ("Source", P.get("source", "")),
            ("Provenance", (f"{prov.get('source', 'library assets')}"
                            + (f" ({prov['source_id']})" if prov.get("source_id") else "")
                            + (f" · {prov['method']}" if prov.get("method") else "")
                            + (f" · {prov['url']}" if prov.get("url") else ""))),
            ("Evidence", f"{P.get('evidence', 'external')} "
             "(verified = measured · external = third-party database · "
             "internal = this platform's model · heuristic = assumed "
             "formula · unavailable = deliberately withheld)"),
            ("Probabilities", f"{P.get('probs_source_label', '')} "
             f"[probs_source={P.get('probs_source', '')}]"),
            ("ΔΔG (L3 head)", "available — ProteinMPNN log-odds"
             if ddg_allowed(P) else
             "unavailable — own-GNN log-odds cannot feed the "
             "ProteinMPNN-trained head (checked core path withholds it)"),
            ("Confidence column", f"{confidence_label(P)} "
             f"[confidence_source={P.get('confidence_source', 'unknown')}]"),
            ("Chain loaded", f"{P.get('chain', 'A')} of "
             f"{', '.join(P.get('chains') or ['A'])}"),
        ]
        for k, v in rows:
            st.markdown(f"**{k}:** {v}")
        if P.get("quality_lines"):
            st.markdown("**Structural quality report**")
            for ln in P["quality_lines"]:
                st.markdown(f"- {ln}")
        elif P.get("source_kind") == "library":
            st.markdown("- Library assets are precomputed (coordinates, "
                        "mesh, ProteinMPNN probabilities); no per-file "
                        "quality report or parser warnings were stored "
                        "with them, so none are invented here.")
        lig = P.get("ligands") or []
        if lig:
            st.markdown("**Ligands / ions preserved (pocket view):** "
                        + ", ".join(f"{g['name']} ({g.get('kind', 'ligand')}, "
                                    f"chain {g.get('chain', '')}{g.get('num', '')})"
                                    for g in lig))
        render_warnings(P.get("warnings"))


def fetch_alphafold_into(mode_key, accession):
    """Fetch AlphaFold ProteinRecord for an accession and stash it as the
    mode's loaded structure. Errors are shown, not raised."""
    try:
        with st.spinner(f"Fetching AlphaFold model for {accession}…"):
            record = pc.fetch_alphafold_protein(accession)
    except Exception as e:
        st.error(f"Could not fetch AlphaFold model for {accession}: {e}")
        return False
    st.session_state[f"{mode_key}_af_record"] = record
    return True


def build_P_from_af_record(mode_key, record, source_kind="live"):
    """Chain/range controls + P for a fetched AlphaFold ProteinRecord."""
    structure = record.structure
    chain = structure.default_chain().chain_id
    if len(structure.chain_ids) > 1:
        chain = st.selectbox("Chain", structure.chain_ids,
                             index=structure.chain_ids.index(chain),
                             key=f"{mode_key}_af_chain")
    r1, r2 = st.columns(2)
    lo = r1.number_input("Residue range start (0 = full protein)", 0, 100000, 0,
                         key=f"{mode_key}_af_lo")
    hi = r2.number_input("Residue range end (0 = full protein)", 0, 100000, 0,
                         key=f"{mode_key}_af_hi")
    acc = record.accession or "alphafold"
    key = f"af|{mode_key}|{acc}|{chain}|{int(lo)}|{int(hi)}"
    return cached_P(key, lambda: process_structure_record(
        structure, chain=chain, lo=int(lo) or None, hi=int(hi) or None,
        name=record.name or acc, accession=acc, organism=record.organism,
        source=("AlphaFold DB structure (external prediction, pLDDT) · "
                "Apon GNN v4 probabilities (own_gnn, 28.6% top-1 cluster-held-out)"),
        source_kind=source_kind,
        structure_filename=f"{acc}.pdb",
        download_note=("Reconstructed PDB from the parsed AlphaFold "
                       "coordinates (selected chain/range); the original "
                       "AlphaFold file is at alphafold.ebi.ac.uk.")))


def burial_color(neigh, idx, catalytic):
    if idx in catalytic: return CAT
    return CORE if neigh >= 18 else MID if neigh >= 12 else SURF


def studio_layout(fig, verts, height=720):
    centre = (verts.min(0)+verts.max(0))/2
    half = float((verts.max(0)-verts.min(0)).max())/2+3
    rng = [[float(centre[i]-half), float(centre[i]+half)] for i in range(3)]
    axis = lambda r: dict(visible=False, range=r, showbackground=False)
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=10, b=0),
                      paper_bgcolor="#ffffff", font=dict(color="#111827", size=15),
                      scene=dict(xaxis=axis(rng[0]), yaxis=axis(rng[1]), zaxis=axis(rng[2]),
                                 aspectmode="manual", aspectratio=dict(x=1, y=1, z=1),
                                 bgcolor="#e8ecf1",
                                 camera=dict(eye=dict(x=1.35, y=-1.35, z=0.75))),
                      legend=dict(orientation="h", y=-0.02, font=dict(size=15, color="#111827")))
    return fig


# ---------------- Phase 3: provenance guards, colouring, edges ----------------
SS_MODE = "Secondary structure (approx. heuristic)"
BURIAL_MODE = "Burial (core / middle / surface)"


def ddg_allowed(P):
    """L3 ΔΔG head was trained on ProteinMPNN log-odds. Only show its values
    when probs_source is exactly "proteinmpnn" (library). Live/upload are
    tagged "own_gnn" — substituting GNN log-odds is a source mismatch, so
    ΔΔG is withheld. This mirrors the core guard: every ΔΔG number in the
    UI comes from pc.predict_ddg_checked / pc.additive_ddg_checked with
    the same tag, so display and computation cannot disagree."""
    return P.get("probs_source") == "proteinmpnn"


def confidence_label(P):
    """Never conflate AlphaFold pLDDT with a crystallographic B-factor.
    Keyed off the record's confidence_source ("pLDDT" / "B-factor" /
    "unknown"), set by the core parser/fetcher from the actual origin."""
    return P.get("confidence_kind") or confidence_kind_for(
        P.get("confidence_source"))


def colour_modes(P):
    conf = ("AlphaFold pLDDT (confidence)" if confidence_label(P) == "AlphaFold pLDDT"
            else "B-factor column (not pLDDT)")
    return [BURIAL_MODE, SS_MODE, "Chain", "Amino-acid category", conf,
            "SASA / burial proxy", "Interface / pocket",
            "Match / mismatch", "Model confidence"]


def secondary_structure(P):
    """Approximate H/E/C from Cα geometry only (NOT DSSP — no H-bonds are
    computed; library assets have no atom names). Helix: tight i→i+3 turn.
    Strand: locally extended AND a non-local extended partner nearby (sheet
    pairing). Sanity: myoglobin → mostly H, GFP → mostly E. Runs <3 smoothed."""
    if P.get("_ss") is not None and len(P["_ss"]) == len(P["seq"]):
        return P["_ss"]
    ca = np.asarray(P["ca"], dtype=float); L = len(ca)
    D = np.linalg.norm(ca[:, None] - ca[None], axis=2)
    def dg(k):  # d(i, i+k) per i, inf out of range
        out = np.full(L, np.inf)
        if k >= 0:
            out[:L - k] = np.diag(D, k)
        else:
            out[-k:] = np.diag(D, k)
        return out
    helix = (dg(3) < 6.0) & (dg(2) < 6.5)  # dg(2) centred approx via i,i+2
    ext = np.full(L, False)
    if L > 2:
        ext[1:-1] = np.linalg.norm(ca[2:] - ca[:-2], axis=1) > 6.2
    sep = np.abs(np.arange(L)[:, None] - np.arange(L)[None])
    partner = ((D < 6.5) & (sep > 4) & ext[None, :]).any(1)
    ss = ["H" if helix[i] else "E" if ext[i] and partner[i] else "C"
          for i in range(L)]
    i = 0
    while i < L:  # drop H/E runs shorter than 3
        j = i
        while j < L and ss[j] == ss[i]:
            j += 1
        if ss[i] in "HE" and j - i < 3:
            ss[i:j] = ["C"] * (j - i)
        i = j
    for i in range(1, L - 1):
        if ss[i] == "C" and ss[i - 1] == ss[i + 1] in "HE":
            ss[i] = ss[i - 1]
    P["_ss"] = ss
    return ss


AA_CAT = {}
for _cat, _aas in [("Hydrophobic", "AVILM"), ("Aromatic", "FWY"),
                   ("Polar", "STNQ"), ("Positive", "KRH"),
                   ("Negative", "DE"), ("Special (G/P/C)", "GPC")]:
    for _a in _aas:
        AA_CAT[_a] = _cat
CAT_COLORS = {"Hydrophobic": "#f2c14e", "Aromatic": "#8e44ad", "Polar": "#2ca58d",
              "Positive": "#2456d6", "Negative": "#e02318", "Special (G/P/C)": "#7f8c9b"}
SS_COLORS = {"H": "#d6336c", "E": "#2456d6", "C": "#9aa7b8"}
CHAIN_COLORS = ["#2456d6", "#e67e00", "#1a9850", "#8e44ad", "#c2189e", "#0aa6a6"]


def pocket_residues(P, cutoff=5.0):
    """Residue indices with any atom within `cutoff` Å of a ligand atom.
    Integration point: P['interface'] from core, if supplied, is merged in."""
    idx = set(int(i) for i in P.get("interface", []) or [])
    lig = [g for g in P.get("ligands", []) or [] if len(g.get("atoms", []))]
    if lig:
        latoms = np.vstack([np.asarray(g["atoms"], dtype=float) for g in lig])
        atoms = np.asarray(P["atoms"], dtype=float)
        ares = np.asarray(P["atom_res"]).astype(int)
        for s in range(0, len(atoms), 2000):
            d = np.linalg.norm(atoms[s:s + 2000, None] - latoms[None], axis=2)
            idx |= set(int(ares[s + k]) for k in np.where((d < cutoff).any(1))[0])
    return sorted(i for i in idx if 0 <= i < len(P["seq"]))


def _gradient(stops, t):
    """stops: [(pos0-1, (r,g,b)), ...] -> 'rgb(r,g,b)' at t in [0,1]."""
    t = min(1.0, max(0.0, float(t)))
    for (p0, c0), (p1, c1) in zip(stops, stops[1:]):
        if t <= p1:
            f = 0.0 if p1 == p0 else (t - p0) / (p1 - p0)
            rgb = [round(c0[i] + f * (c1[i] - c0[i])) for i in range(3)]
            return f"rgb({rgb[0]},{rgb[1]},{rgb[2]})"
    c = stops[-1][1]
    return f"rgb({c[0]},{c[1]},{c[2]})"


def residue_colours(P, mode):
    """Returns dict(colors, numeric, colorscale, cmin, cmax, bar_title,
    legend=[(color,label)], note, rgb=[per-residue rgb strings])."""
    seq, L = P["seq"], len(P["seq"])
    neigh = np.asarray(P["neigh"], dtype=float)
    pred = [AA[i] for i in P["probs"].argmax(1)]
    out = dict(numeric=False, colorscale=None, cmin=None, cmax=None,
               bar_title="", legend=[], note="")
    if mode in ("Core vs surface", BURIAL_MODE):
        out["colors"] = [burial_color(neigh[i], i, P["catalytic"]) for i in range(L)]
        out["legend"] = [(CORE, "core"), (MID, "middle"), (SURF, "surface")] + \
                        ([(CAT, "catalytic")] if P["catalytic"] else [])
        out["note"] = "Burial = Cα neighbours <10 Å (core ≥18, middle 12–17, surface <12)."
    elif mode == SS_MODE:
        ss = secondary_structure(P)
        out["colors"] = [SS_COLORS[s] for s in ss]
        out["legend"] = [(SS_COLORS["H"], "helix (approx.)"),
                         (SS_COLORS["E"], "strand (approx.)"),
                         (SS_COLORS["C"], "coil / loop")]
        out["note"] = ("Secondary structure is an approximate Cα-geometry heuristic "
                       "(tight i→i+3 = helix; extended + non-local partner = strand), "
                       "not DSSP. Treat boundaries as ±1–2 residues.")
    elif mode == "Chain":
        rc = P.get("residue_chains")
        if rc and len(rc) == L and len(set(rc)) > 1:
            chains = sorted(set(rc))
            cmap = {c: CHAIN_COLORS[i % len(CHAIN_COLORS)] for i, c in enumerate(chains)}
            out["colors"] = [cmap[c] for c in rc]
            out["legend"] = [(cmap[c], f"chain {c}") for c in chains]
            out["note"] = f"{len(chains)} chains loaded."
        else:
            ch = P.get("chain") or "A"
            out["colors"] = [CHAIN_COLORS[0]] * L
            out["legend"] = [(CHAIN_COLORS[0], f"chain {ch} (only chain loaded)")]
            out["note"] = ("Only one chain is loaded in this view (the loader picks a "
                           "single chain), so chain colouring is uniform. Multi-chain "
                           "colouring activates if per-residue chain data is supplied.")
    elif mode == "Amino-acid category":
        out["colors"] = [CAT_COLORS[AA_CAT.get(a, "Polar")] for a in seq]
        out["legend"] = [(c, k) for k, c in CAT_COLORS.items()]
        out["note"] = "Categories: hydrophobic / aromatic / polar / + / − / special (G, P, C)."
    elif mode.startswith("AlphaFold pLDDT"):
        v = np.asarray(P["plddt"], dtype=float)
        bins = [(90, "#0053d6", "pLDDT >90 (very high)"), (70, "#65cbf3", "70–90 (confident)"),
                (50, "#ffdb13", "50–70 (low)"), (-1, "#ff7d45", "<50 (very low)")]
        out["colors"] = [next(c for th, c, _ in bins if x > th) for x in v]
        out["legend"] = [(c, lab) for _, c, lab in bins]
        out["note"] = ("AlphaFold pLDDT per-residue confidence (0–100, higher = more "
                       "confident). This is a prediction-confidence score, not a "
                       "crystallographic B-factor.")
    elif mode.startswith("B-factor"):
        v = np.asarray(P["plddt"], dtype=float)
        out.update(numeric=True, colors=list(v), colorscale="Viridis",
                   cmin=float(np.percentile(v, 2)), cmax=float(np.percentile(v, 98)),
                   bar_title="B-factor (Å²)")
        stops = [(0, (68, 1, 84)), (0.5, (33, 145, 140)), (1, (253, 231, 37))]
        lo, hi = out["cmin"], max(out["cmax"], out["cmin"] + 1e-6)
        out["rgb"] = [_gradient(stops, (x - lo) / (hi - lo)) for x in v]
        if P.get("confidence_source") == "B-factor":
            out["note"] = ("Experimental B-factors (Å²; higher = more thermal "
                           "motion / disorder — the opposite direction from "
                           "pLDDT). This structure came from RCSB PDB, so the "
                           "column is labelled B-factor, not pLDDT.")
        else:
            out["note"] = ("Values are the B-factor column (Å²) of unknown "
                           "origin: experimental B-factor (higher = more "
                           "disordered) if this is an experimental structure, "
                           "pLDDT (higher = more confident) only if it is an "
                           "AlphaFold model. The file does not say which, so "
                           "it is NOT labelled pLDDT here.")
    elif mode == "SASA / burial proxy":
        # exposure proxy from neighbour count — NOT a computed SASA
        v = np.clip(1.0 - neigh / 28.0, 0, 1)
        out.update(numeric=True, colors=list(v), colorscale="Turbo",
                   cmin=0, cmax=1, bar_title="exposure proxy")
        stops = [(0, (36, 86, 214)), (0.5, (10, 166, 166)), (1, (245, 130, 11))]
        out["rgb"] = [_gradient(stops, x) for x in v]
        out["note"] = ("Exposure proxy = 1 − (Cα neighbours <10 Å)/28, clipped to [0,1]. "
                       "A burial proxy, not a Shrake–Rupley SASA in Å².")
    elif mode == "Interface / pocket":
        pocket = set(pocket_residues(P))
        cat = set(P["catalytic"])
        out["colors"] = [CAT if i in pocket else "#c2189e" if i in cat else "#c3ccd8"
                         for i in range(L)]
        out["legend"] = [(CAT, "pocket / interface (≤5 Å of ligand)"),
                         ("#c3ccd8", "other residues")] + \
                        ([("#c2189e", "catalytic")] if cat else [])
        out["note"] = (f"{len(pocket)} pocket/interface residues (≤5 Å of a ligand atom)."
                       if pocket else
                       "No ligand/interface data in the loaded structure, so no pocket "
                       "residues can be marked (grey). Load a PDB ID or upload a "
                       "structure with HETATM ligands "
                       "to populate this.")
    elif mode == "Match / mismatch":
        out["colors"] = ["#1a9850" if pred[i] == seq[i] else "#d73027" for i in range(L)]
        out["legend"] = [("#1a9850", "model top-1 = real"), ("#d73027", "mismatch")]
        out["note"] = "Whether the inverse-folding model's top-1 amino acid equals the real one."
    else:  # Model confidence
        v = np.asarray(P["probs"], dtype=float).max(1)
        out.update(numeric=True, colors=list(v), colorscale="Blues",
                   cmin=0, cmax=1, bar_title="p(top AA)")
        stops = [(0, (222, 235, 247)), (1, (8, 48, 107))]
        out["rgb"] = [_gradient(stops, x) for x in v]
        out["note"] = "Model probability of its top-1 amino acid at each position."
    if "rgb" not in out:
        out["rgb"] = list(out["colors"])
    return out


def _legend_traces(fig, legend):
    for c, lab in legend:
        fig.add_trace(go.Scatter3d(x=[None], y=[None], z=[None], mode="markers",
                                   name=lab, hoverinfo="skip",
                                   marker=dict(size=12, color=c,
                                               line=dict(color="#111827", width=1))))


def _line_arrays(pts_a, pts_b):
    """Segment endpoint arrays -> x/y/z lists with None breaks (vectorised)."""
    n = len(pts_a)
    arr = np.full((n * 3, 3), np.nan)
    arr[0::3] = pts_a; arr[1::3] = pts_b
    return arr[:, 0], arr[:, 1], arr[:, 2]


@st.cache_data(show_spinner=False)
def _mesh_edge_segments(verts, faces, strength):
    """Real-shape edges for the dissection ghost, as segment endpoint arrays.

    Two complementary sets (a static trace cannot be a true view-dependent
    silhouette, so we draw the shape's actual geometry):
    * decimated wireframe — mesh edges between voxel representatives
      (spacing shrinks as strength rises), a net that follows the real surface;
    * feature edges — original mesh edges whose adjacent face normals differ
      by more than a dihedral threshold (creases / rims), subsampled to a cap.
    Returns (wire_a, wire_b, feat_a, feat_b)."""
    v = np.asarray(verts, dtype=float); f = np.asarray(faces).astype(int)
    s = min(100, max(0, int(strength))) / 100.0
    spacing = 4.6 - 1.8 * s            # 4.6 Å (weak) -> 2.8 Å (strong)
    key = np.floor((v - v.min(0)) / spacing).astype(np.int64)
    dims = key.max(0) + 1
    code = (key[:, 0] * dims[1] + key[:, 1]) * dims[2] + key[:, 2]
    _, first, vid = np.unique(code, return_index=True, return_inverse=True)
    vf = vid[f]
    e = np.vstack([vf[:, [0, 1]], vf[:, [1, 2]], vf[:, [2, 0]]])
    e = np.sort(e, axis=1); e = np.unique(e[e[:, 0] != e[:, 1]], axis=0)
    wa, wb = v[first[e[:, 0]]], v[first[e[:, 1]]]
    keep = np.linalg.norm(wb - wa, axis=1) < 2.3 * spacing
    wa, wb = wa[keep], wb[keep]
    if len(wa) > 9000:  # deterministic thinning for very large meshes
        sel = np.linspace(0, len(wa) - 1, 9000).astype(int)
        wa, wb = wa[sel], wb[sel]
    # feature (crease) edges from dihedral angles
    nrm = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    nrm /= np.linalg.norm(nrm, axis=1, keepdims=True) + 1e-12
    E = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    E = np.sort(E, axis=1)
    face_of = np.tile(np.arange(len(f)), 3)
    uniq, inv, counts = np.unique(E, axis=0, return_inverse=True, return_counts=True)
    order = np.argsort(inv, kind="stable")
    fo = face_of[order]
    starts = np.searchsorted(inv[order], np.arange(len(uniq)))
    two = counts == 2
    dot = np.clip(np.sum(nrm[fo[starts[two]]] * nrm[fo[starts[two] + 1]], axis=1), -1, 1)
    ang = np.degrees(np.arccos(dot))
    thresh = 62 - 24 * s              # 62° (weak) -> 38° (strong)
    feat = uniq[two][ang > thresh]
    boundary = uniq[counts == 1]
    if len(boundary):
        feat = np.vstack([feat, boundary]) if len(feat) else boundary
    if len(feat) > 3500:
        sel = np.linspace(0, len(feat) - 1, 3500).astype(int)
        feat = feat[sel]
    fa, fb = (v[feat[:, 0]], v[feat[:, 1]]) if len(feat) else \
        (np.empty((0, 3)), np.empty((0, 3)))
    return wa, wb, fa, fb


def add_shape_edges(fig, verts, faces, strength=70, name="real-shape edges"):
    """Dark navy wireframe + near-black feature edges over the ghost/surface.
    Strong contrast against the light scene background at any strength."""
    wa, wb, fa, fb = _mesh_edge_segments(np.asarray(verts), np.asarray(faces),
                                         int(strength))
    s = min(100, max(0, int(strength))) / 100.0
    if len(wa):
        x, y, z = _line_arrays(wa, wb)
        fig.add_trace(go.Scatter3d(
            x=x, y=y, z=z, mode="lines", name=name, hoverinfo="skip",
            line=dict(color=f"rgba(8,20,51,{0.55 + 0.45 * s:.2f})",
                      width=1.6 + 2.4 * s)))
    if len(fa):
        x, y, z = _line_arrays(fa, fb)
        fig.add_trace(go.Scatter3d(
            x=x, y=y, z=z, mode="lines", name="feature / crease edges",
            hoverinfo="skip",
            line=dict(color=f"rgba(3,8,26,{0.75 + 0.25 * s:.2f})",
                      width=2.2 + 2.8 * s)))
    return len(wa) + len(fa)


def _spline(ca, per=6):
    """Catmull-Rom spline through Cα points; returns (points, residue_idx)."""
    ca = np.asarray(ca, dtype=float); L = len(ca)
    if L < 3:
        return ca, np.arange(L)
    ext = np.vstack([ca[0], ca, ca[-1]])
    t = np.linspace(0, 1, per, endpoint=False)
    pts, idx = [], []
    for i in range(L - 1):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        seg = (0.5 * ((2 * p1) + (-p0 + p2) * t[:, None] +
                      (2 * p0 - 5 * p1 + 4 * p2 - p3) * t[:, None] ** 2 +
                      (-p0 + 3 * p1 - 3 * p2 + p3) * t[:, None] ** 3))
        pts.append(seg); idx += [i] * per
    pts.append(ca[-1:]); idx.append(L - 1)
    return np.vstack(pts), np.array(idx)


def _selected_marker(fig, P, selected, xyz=None, size=19):
    c = np.asarray(P["ca"], dtype=float)[selected] if xyz is None else xyz
    fig.add_trace(go.Scatter3d(
        x=[c[0]], y=[c[1]], z=[c[2]], mode="markers+text", hoverinfo="skip",
        name=f"selected {AA3.get(P['seq'][selected], '')}{int(P['nums'][selected])}",
        text=[f"{AA3.get(P['seq'][selected], '')}{int(P['nums'][selected])}"],
        textposition="top center", textfont=dict(size=16, color="#0b1e3f"),
        marker=dict(size=size, color="#ffd400", line=dict(color="#111827", width=2))))


def shape_figure(P, selected, mode=BURIAL_MODE, show_edges=False, edge_strength=70):
    verts, faces, colors, v_res = P["mesh"]
    fig = go.Figure()
    floor_z = float(verts[:, 2].min()-2.5)
    gx = [float(verts[:, 0].min()-6), float(verts[:, 0].max()+6)]
    gy = [float(verts[:, 1].min()-6), float(verts[:, 1].max()+6)]
    fig.add_trace(go.Mesh3d(x=[gx[0], gx[1], gx[1], gx[0]], y=[gy[0], gy[0], gy[1], gy[1]],
                            z=[floor_z]*4, i=[0, 0], j=[1, 2], k=[2, 3], color="#f4f6f8",
                            flatshading=True, hoverinfo="skip",
                            lighting=dict(ambient=1.0, diffuse=0.0), showlegend=False))
    fig.add_trace(go.Mesh3d(x=verts[:, 0]+2.0, y=verts[:, 1]+2.0,
                            z=np.full(len(verts), floor_z+0.05),
                            i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                            color="#1a2433", opacity=0.22, flatshading=True, hoverinfo="skip",
                            lighting=dict(ambient=1.0, diffuse=0.0), showlegend=False))
    spec = residue_colours(P, mode)
    if mode == BURIAL_MODE:
        vcol = [f"rgb({r},{g},{b})" for r, g, b in colors]  # precomputed mesh colours
    else:
        vcol = [spec["rgb"][int(r)] for r in v_res]
    fig.add_trace(go.Mesh3d(x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
                            i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                            vertexcolor=vcol,
                            flatshading=False, name="molecular surface",
                            lighting=dict(ambient=0.45, diffuse=0.95, specular=0.65,
                                          roughness=0.35, fresnel=0.25),
                            lightposition=dict(x=120, y=-80, z=160),
                            text=[f'{AA3.get(P["seq"][r], "")}{int(P["nums"][r])}' for r in v_res],
                            hoverinfo="text"))
    if show_edges:
        add_shape_edges(fig, verts, faces, edge_strength)
    _legend_traces(fig, spec["legend"])
    sel = P["atoms"][P["atom_res"] == selected]
    fig.add_trace(go.Scatter3d(x=sel[:, 0], y=sel[:, 1], z=sel[:, 2], mode="markers",
                               name=f"selected {AA3.get(P['seq'][selected],'')}{int(P['nums'][selected])}",
                               marker=dict(size=13, color="#ffd400", opacity=0.95,
                                           line=dict(color="#111827", width=2)),
                               hoverinfo="skip"))
    return studio_layout(fig, verts)


def network_figure(P, mode, selected):
    cas = P["ca"]; probs = P["probs"]; seq = P["seq"]
    ex, ey, ez = [], [], []
    # edges via distance matrix (L<=1500 fine)
    d = np.linalg.norm(cas[:, None]-cas[None], axis=2)
    ii, jj = np.where((d < 10) & (np.arange(len(cas))[:, None] < np.arange(len(cas))[None]-1))
    for i, j in zip(ii, jj):
        ex += [cas[i, 0], cas[j, 0], None]; ey += [cas[i, 1], cas[j, 1], None]
        ez += [cas[i, 2], cas[j, 2], None]
    fig = go.Figure()
    fig.add_trace(go.Scatter3d(x=ex, y=ey, z=ez, mode="lines", name="neighbours <10 Å",
                               line=dict(color="rgba(25,55,120,0.45)", width=3), hoverinfo="skip"))
    fig.add_trace(go.Scatter3d(x=cas[:, 0], y=cas[:, 1], z=cas[:, 2], mode="lines",
                               name="backbone", line=dict(color="#123a8f", width=9), hoverinfo="skip"))
    pred = [AA[i] for i in probs.argmax(1)]
    spec = residue_colours(P, mode)
    marker = dict(size=10, color=spec["colors"], line=dict(color="#111827", width=1))
    if spec["numeric"]:
        marker.update(colorscale=spec["colorscale"], cmin=spec["cmin"],
                      cmax=spec["cmax"], colorbar=dict(title=spec["bar_title"]))
    _legend_traces(fig, spec["legend"])
    fig.add_trace(go.Scatter3d(x=cas[:, 0], y=cas[:, 1], z=cas[:, 2], mode="markers",
                               name="residues (Cα nodes)", marker=marker,
                               text=[f"{AA3.get(seq[i],'')}{int(P['nums'][i])}: real {seq[i]}, "
                                     f"predicted {pred[i]} ({probs[i].max()*100:.0f}%), "
                                     f"{int(P['neigh'][i])} neighbours" for i in range(len(seq))],
                               hoverinfo="text"))
    c = cas[selected]
    fig.add_trace(go.Scatter3d(x=[c[0]], y=[c[1]], z=[c[2]], mode="markers", name="selected",
                               marker=dict(size=19, color="#ffd400",
                                           line=dict(color="#111827", width=2)), hoverinfo="skip"))
    return studio_layout(fig, cas)


def ribbon_figure(P, selected, mode=SS_MODE):
    """Cartoon-ish ribbon: Catmull-Rom spline tube through Cα, segment width
    and (in SS mode) colour by approximate secondary structure — helix wide
    pink, strand medium blue, coil thin grey. Not a true DSSP cartoon."""
    ca = np.asarray(P["ca"], dtype=float)
    pts, ridx = _spline(ca, per=6)
    spec = residue_colours(P, mode)
    ss = secondary_structure(P)
    fig = go.Figure()
    # group consecutive spline points by (colour, width class)
    widths = {"H": 16, "E": 12, "C": 5}
    groups = {}
    for k in range(len(pts) - 1):
        r = int(ridx[k])
        col = spec["rgb"][r]
        w = widths[ss[r]] if mode == SS_MODE else 10
        groups.setdefault((col, w), []).append(k)
    for (col, w), ks in groups.items():
        a = pts[np.array(ks)]; b = pts[np.array(ks) + 1]
        x, y, z = _line_arrays(a, b)
        fig.add_trace(go.Scatter3d(x=x, y=y, z=z, mode="lines", hoverinfo="skip",
                                   showlegend=False,
                                   line=dict(color=col, width=w)))
    _legend_traces(fig, spec["legend"] or [(SS_COLORS["H"], "helix (approx.)")])
    _selected_marker(fig, P, selected)
    return studio_layout(fig, ca)


def backbone_figure(P, selected, mode=BURIAL_MODE):
    """Backbone trace: N–CA–C polyline when backbone atoms are loaded
    (live/upload), else Cα spline (library assets store no atom names).
    Cα markers carry the selected colouring."""
    ca = np.asarray(P["ca"], dtype=float)
    spec = residue_colours(P, mode)
    fig = go.Figure()
    bb = P.get("backbone")
    if bb is not None and np.asarray(bb).shape[0] == len(ca):
        bb = np.asarray(bb, dtype=float)          # L x 4 x 3 (N, CA, C, O)
        trace = bb[:, :3].reshape(-1, 3)          # N-CA-C-N-CA-C…
        name = "backbone (N–Cα–C)"
    else:
        trace, _ = _spline(ca, per=6)
        name = "backbone (Cα spline — atom names not in library assets)"
    fig.add_trace(go.Scatter3d(x=trace[:, 0], y=trace[:, 1], z=trace[:, 2],
                               mode="lines", name=name, hoverinfo="skip",
                               line=dict(color="#334155", width=7)))
    marker = dict(size=9, color=spec["colors"], line=dict(color="#111827", width=1))
    if spec["numeric"]:
        marker.update(colorscale=spec["colorscale"], cmin=spec["cmin"],
                      cmax=spec["cmax"], colorbar=dict(title=spec["bar_title"]))
    fig.add_trace(go.Scatter3d(
        x=ca[:, 0], y=ca[:, 1], z=ca[:, 2], mode="markers", name="residues (Cα)",
        marker=marker,
        text=[f"{AA3.get(P['seq'][i], '')}{int(P['nums'][i])}" for i in range(len(ca))],
        hoverinfo="text"))
    _legend_traces(fig, spec["legend"])
    _selected_marker(fig, P, selected)
    return studio_layout(fig, ca)


EL_COLORS = {"C": "#3a3f44", "N": "#2456d6", "O": "#e02318", "S": "#e6b800",
             "SE": "#e6b800", "P": "#f5820b", "FE": "#b5533c", "ZN": "#7d8aa5",
             "MG": "#2ca58d", "CA": "#8e9aaf", "CL": "#1a9850", "F": "#66c2a5"}


def _bonds(xyz, els=None, max_bond=1.95):
    """Inferred covalent bonds by distance (heavy atoms; S allows 2.25 Å)."""
    n = len(xyz)
    if n < 2 or n > 600:
        return np.empty((0, 3)), np.empty((0, 3))
    d = np.linalg.norm(xyz[:, None] - xyz[None], axis=2)
    lim = np.full((n, n), max_bond)
    if els:
        s_idx = [i for i, e in enumerate(els) if e in ("S", "SE")]
        lim[s_idx, :] = 2.25; lim[:, s_idx] = 2.25
    ii, jj = np.where((d > 0.4) & (d < lim) &
                      (np.arange(n)[:, None] < np.arange(n)[None]))
    return xyz[ii], xyz[jj]


def ballstick_figure(P, selected, radius=9.0):
    """Ball-and-stick for the selected residue's spatial neighbourhood
    (Cα within `radius` Å, nearest 14 residues). Bonds inferred by distance;
    atom colours by element when known, else by amino-acid category."""
    ca = np.asarray(P["ca"], dtype=float)
    d = np.linalg.norm(ca - ca[selected], axis=1)
    nbrs = [i for i in np.argsort(d) if d[i] <= radius or abs(int(i) - selected) <= 1][:14]
    nbrs = sorted(set(int(i) for i in nbrs) | {selected})
    atoms = np.asarray(P["atoms"], dtype=float)
    ares = np.asarray(P["atom_res"]).astype(int)
    keep = np.isin(ares, nbrs)
    xyz, kres = atoms[keep], ares[keep]
    els = [P["atom_el"][k] for k in np.where(keep)[0]] if P.get("atom_el") else None
    names = [P["atom_name"][k] for k in np.where(keep)[0]] if P.get("atom_name") else [""] * len(xyz)
    fig = go.Figure()
    pts, _ = _spline(ca, per=4)
    fig.add_trace(go.Scatter3d(x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="lines",
                               name="backbone context", hoverinfo="skip",
                               line=dict(color="rgba(120,135,160,0.5)", width=4)))
    ba, bb = _bonds(xyz, els)
    if len(ba):
        x, y, z = _line_arrays(ba, bb)
        fig.add_trace(go.Scatter3d(x=x, y=y, z=z, mode="lines", name="bonds (inferred)",
                                   hoverinfo="skip",
                                   line=dict(color="#475569", width=6)))
    if els:
        colors = [EL_COLORS.get(e, "#888888") for e in els]
        _legend_traces(fig, [(EL_COLORS[e], e) for e in sorted(set(els))
                             if e in EL_COLORS])
    else:
        colors = [CAT_COLORS[AA_CAT.get(P["seq"][r], "Polar")] for r in kres]
        _legend_traces(fig, [(c, k) for k, c in CAT_COLORS.items()])
    sizes = [15 if r == selected else 10 for r in kres]
    fig.add_trace(go.Scatter3d(
        x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="markers", name="atoms",
        marker=dict(size=sizes, color=colors, line=dict(color="#111827", width=1)),
        text=[f"{AA3.get(P['seq'][r], '')}{int(P['nums'][r])} {names[k]}"
              for k, r in enumerate(kres)], hoverinfo="text"))
    _selected_marker(fig, P, selected, size=10)
    return studio_layout(fig, ca), nbrs


def ligand_figure(P, selected):
    """Ligand/pocket view. Returns (fig, pocket_idx, has_ligand). Without
    ligand data the figure shows backbone context only and the UI explains
    the view is unavailable for this structure."""
    ca = np.asarray(P["ca"], dtype=float)
    pocket = pocket_residues(P)
    lig = [g for g in P.get("ligands", []) or [] if len(g.get("atoms", []))]
    fig = go.Figure()
    pts, _ = _spline(ca, per=4)
    fig.add_trace(go.Scatter3d(x=pts[:, 0], y=pts[:, 1], z=pts[:, 2], mode="lines",
                               name="backbone", hoverinfo="skip",
                               line=dict(color="rgba(51,65,85,0.65)", width=6)))
    if pocket:
        fig.add_trace(go.Scatter3d(
            x=ca[pocket, 0], y=ca[pocket, 1], z=ca[pocket, 2], mode="markers",
            name=f"pocket residues ({len(pocket)}, ≤5 Å)",
            marker=dict(size=13, color=CAT, line=dict(color="#111827", width=1)),
            text=[f"{AA3.get(P['seq'][i], '')}{int(P['nums'][i])}" for i in pocket],
            hoverinfo="text"))
        atoms = np.asarray(P["atoms"], dtype=float)
        ares = np.asarray(P["atom_res"]).astype(int)
        keep = np.isin(ares, pocket)
        fig.add_trace(go.Scatter3d(
            x=atoms[keep, 0], y=atoms[keep, 1], z=atoms[keep, 2], mode="markers",
            name="pocket atoms", hoverinfo="skip",
            marker=dict(size=6, color="rgba(224,35,24,0.55)")))
    for g in lig:
        xyz = np.asarray(g["atoms"], dtype=float)
        els = g.get("atom_el") or ["C"] * len(xyz)
        ba, bb = _bonds(xyz, els, max_bond=1.9)
        if len(ba):
            x, y, z = _line_arrays(ba, bb)
            fig.add_trace(go.Scatter3d(x=x, y=y, z=z, mode="lines", hoverinfo="skip",
                                       name=f"{g['name']} bonds",
                                       line=dict(color="#7c2d12", width=7)))
        fig.add_trace(go.Scatter3d(
            x=xyz[:, 0], y=xyz[:, 1], z=xyz[:, 2], mode="markers",
            name=f"ligand {g['name']} {g.get('chain', '')}{g.get('num', '')}",
            marker=dict(size=14, color=[EL_COLORS.get(e, "#c2189e") for e in els],
                        line=dict(color="#111827", width=1.5)),
            text=[f"{g['name']} {n} ({e})" for n, e in
                  zip(g.get("atom_name") or [""] * len(xyz), els)],
            hoverinfo="text"))
    _selected_marker(fig, P, selected)
    return studio_layout(fig, ca), pocket, bool(lig)


def _layer_factor(neigh):
    """Explode weight by burial layer: core stays, surface peels furthest."""
    return np.where(neigh >= 18, 0.12, np.where(neigh >= 12, 0.55, 1.0))


def _disulfide_pairs(P):
    """Cys-Cys pairs close in space. Uses SG atoms when names are available
    (live/upload), else Cα distance (library assets store coordinates only).
    Greedy nearest pairing, each Cys used once."""
    seq, ca = P["seq"], P["ca"]
    cys = [i for i, a in enumerate(seq) if a == "C"]
    sg = {}
    if P.get("atom_name"):
        for k, (r, nm) in enumerate(zip(P["atom_res"], P["atom_name"])):
            if nm == "SG":
                sg[int(r)] = P["atoms"][k]
    cand = []
    for a_i, i in enumerate(cys):
        for j in cys[a_i + 1:]:
            if abs(i - j) < 3:
                continue
            if i in sg and j in sg:
                d = float(np.linalg.norm(sg[i] - sg[j])); ok = d < 2.6
            else:
                d = float(np.linalg.norm(ca[i] - ca[j])); ok = d < 7.0
            if ok:
                cand.append((d, i, j))
    pairs, used = [], set()
    for d, i, j in sorted(cand):
        if i not in used and j not in used:
            pairs.append((i, j)); used |= {i, j}
    return pairs


def dissect_figure(P, selected, explode=0.6, granularity="Residues",
                   colour_mode=BURIAL_MODE, show_strings=True,
                   show_neighbours=True, show_disulfide=True,
                   show_ghost=True, show_labels=True,
                   show_edges=True, edge_strength=70):
    """Dissect the protein into components connected by strings.

    Components (residues / atoms / burial layers) separate radially from the
    centroid as `explode` goes 0->1: surface shell moves out most, middle
    less, core stays. Backbone string, neighbour strings (<10 Å in the folded
    structure) and disulfide strings keep connecting the exploded parts.
    """
    ca = np.asarray(P["ca"], dtype=float)
    seq, probs, neigh = P["seq"], P["probs"], np.asarray(P["neigh"])
    L = len(seq)
    centre = ca.mean(0)
    rel = ca - centre
    dist = np.linalg.norm(rel, axis=1)
    direction = rel / np.maximum(dist, 1e-6)[:, None]
    # displacement: layer-weighted, proportional to radius (min 7 Å so even
    # near-centre surface residues visibly peel), scaled by explode slider
    disp = direction * (explode * _layer_factor(neigh)
                        * np.maximum(0.85 * dist, 7.0))[:, None]
    eca = ca + disp                       # exploded Cα positions
    pred = [AA[i] for i in probs.argmax(1)]
    hover = [f"{AA3.get(seq[i],'')}{int(P['nums'][i])}: real {seq[i]}, "
             f"predicted {pred[i]} ({probs[i].max()*100:.0f}%), "
             f"{int(neigh[i])} neighbours, "
             f"{'core' if neigh[i]>=18 else 'middle' if neigh[i]>=12 else 'surface'}"
             for i in range(L)]

    spec = residue_colours(P, colour_mode)

    fig = go.Figure()
    verts, faces, colors, v_res = P["mesh"]
    bounds_pts = [eca, verts] if show_ghost else [eca]
    allpts = np.vstack(bounds_pts)
    floor_z = float(allpts[:, 2].min() - 2.5)
    gx = [float(allpts[:, 0].min() - 6), float(allpts[:, 0].max() + 6)]
    gy = [float(allpts[:, 1].min() - 6), float(allpts[:, 1].max() + 6)]
    fig.add_trace(go.Mesh3d(x=[gx[0], gx[1], gx[1], gx[0]], y=[gy[0], gy[0], gy[1], gy[1]],
                            z=[floor_z] * 4, i=[0, 0], j=[1, 2], k=[2, 3], color="#f4f6f8",
                            flatshading=True, hoverinfo="skip",
                            lighting=dict(ambient=1.0, diffuse=0.0), showlegend=False))
    # ground shadow of the original (unexploded) surface
    fig.add_trace(go.Mesh3d(x=verts[:, 0] + 2.0, y=verts[:, 1] + 2.0,
                            z=np.full(len(verts), floor_z + 0.05),
                            i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                            color="#1a2433", opacity=0.20, flatshading=True, hoverinfo="skip",
                            lighting=dict(ambient=1.0, diffuse=0.0), showlegend=False))
    if show_ghost:
        # Higher-contrast ghost (0.30, was 0.13) + dark real-shape edges so
        # the original shape's outline/creases read clearly on the light
        # background even after components explode away from it.
        fig.add_trace(go.Mesh3d(x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
                                i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                                vertexcolor=[f"rgb({r},{g},{b})" for r, g, b in colors],
                                opacity=0.30, flatshading=False, name="surface ghost (original shape)",
                                lighting=dict(ambient=0.55, diffuse=0.75, specular=0.35),
                                lightposition=dict(x=120, y=-80, z=160), hoverinfo="skip"))
        if show_edges:
            add_shape_edges(fig, verts, faces, edge_strength,
                            name="real-shape edges (original outline)")

    # ---- strings (drawn under components) ----
    dmat = np.linalg.norm(ca[:, None] - ca[None], axis=2)
    if show_strings and show_neighbours:
        ii, jj = np.where((dmat < 10) &
                          (np.arange(L)[:, None] < np.arange(L)[None] - 1))
        ex, ey, ez = [], [], []
        for i, j in zip(ii, jj):
            ex += [eca[i, 0], eca[j, 0], None]; ey += [eca[i, 1], eca[j, 1], None]
            ez += [eca[i, 2], eca[j, 2], None]
        fig.add_trace(go.Scatter3d(x=ex, y=ey, z=ez, mode="lines",
                                   name="neighbour strings <10 Å",
                                   line=dict(color="rgba(25,55,120,0.35)", width=2),
                                   hoverinfo="skip"))
        # selected residue's neighbour strings, emphasised
        nbrs = [j for j in range(L) if j != selected and abs(j - selected) > 1
                and dmat[selected, j] < 10]
        ex, ey, ez = [], [], []
        for j in nbrs:
            ex += [eca[selected, 0], eca[j, 0], None]
            ey += [eca[selected, 1], eca[j, 1], None]
            ez += [eca[selected, 2], eca[j, 2], None]
        if nbrs:
            fig.add_trace(go.Scatter3d(x=ex, y=ey, z=ez, mode="lines",
                                       name="selected residue strings",
                                       line=dict(color="#e67e00", width=5), hoverinfo="skip"))
    if show_strings:
        fig.add_trace(go.Scatter3d(x=eca[:, 0], y=eca[:, 1], z=eca[:, 2], mode="lines",
                                   name="backbone string",
                                   line=dict(color="#123a8f", width=8), hoverinfo="skip"))
        lo, hi = max(0, selected - 1), min(L - 1, selected + 1)
        fig.add_trace(go.Scatter3d(x=eca[lo:hi + 1, 0], y=eca[lo:hi + 1, 1],
                                   z=eca[lo:hi + 1, 2], mode="lines",
                                   name="selected backbone segment",
                                   line=dict(color="#ffd400", width=13), hoverinfo="skip"))
    pairs = _disulfide_pairs(P) if show_disulfide else []
    if pairs:
        ex, ey, ez = [], [], []
        for i, j in pairs:
            ex += [eca[i, 0], eca[j, 0], None]; ey += [eca[i, 1], eca[j, 1], None]
            ez += [eca[i, 2], eca[j, 2], None]
        fig.add_trace(go.Scatter3d(x=ex, y=ey, z=ez, mode="lines",
                                   name=f"disulfide bonds ({len(pairs)})",
                                   line=dict(color="#c2189e", width=7, dash="dash"),
                                   hoverinfo="skip"))

    # ---- components ----
    if granularity == "Atoms":
        atoms = np.asarray(P["atoms"], dtype=float)
        ares = np.asarray(P["atom_res"]).astype(int)
        eatoms = atoms + disp[ares]
        els = P.get("atom_el")
        if els:
            el_color = {"C": "#3a3f44", "N": "#2456d6", "O": "#e02318",
                        "S": "#e6b800", "SE": "#e6b800", "P": "#f5820b"}
            acolors = [el_color.get(e, "#888888") for e in els]
            names = P.get("atom_name") or [""] * len(atoms)
            atext = [f"{hover[r]} · atom {names[k]} ({els[k]})"
                     for k, r in enumerate(ares)]
            for el, lab in [("C", "carbon"), ("N", "nitrogen"), ("O", "oxygen"),
                            ("S", "sulfur")]:
                if el in els:
                    fig.add_trace(go.Scatter3d(x=[None], y=[None], z=[None], mode="markers",
                                               name=lab, hoverinfo="skip",
                                               marker=dict(size=10, color=el_color[el])))
        else:
            acolors = [burial_color(neigh[r], r, P["catalytic"]) for r in ares]
            atext = [hover[r] for r in ares]
            for c, lab in [(CORE, "core atoms"), (MID, "middle atoms"),
                           (SURF, "surface atoms")]:
                fig.add_trace(go.Scatter3d(x=[None], y=[None], z=[None], mode="markers",
                                           name=lab, hoverinfo="skip",
                                           marker=dict(size=10, color=c)))
        fig.add_trace(go.Scatter3d(x=eatoms[:, 0], y=eatoms[:, 1], z=eatoms[:, 2],
                                   mode="markers", name="atoms",
                                   marker=dict(size=5, color=acolors, opacity=0.95,
                                               line=dict(color="#111827", width=0.4)),
                                   text=atext, hoverinfo="text"))
    elif granularity == "Layers":
        for lab, mask, c in [("surface shell", neigh < 12, SURF),
                             ("middle layer", (neigh >= 12) & (neigh < 18), MID),
                             ("core", neigh >= 18, CORE)]:
            idxs = np.where(mask)[0]
            if len(idxs) == 0:
                continue
            fig.add_trace(go.Scatter3d(x=eca[idxs, 0], y=eca[idxs, 1], z=eca[idxs, 2],
                                       mode="markers", name=f"{lab} ({len(idxs)} residues)",
                                       marker=dict(size=13, color=c, opacity=0.95,
                                                   line=dict(color="#111827", width=1)),
                                       text=[hover[i] for i in idxs], hoverinfo="text"))
        cat = [i for i in P["catalytic"] if 0 <= i < L]
        if cat:
            fig.add_trace(go.Scatter3d(x=eca[cat, 0], y=eca[cat, 1], z=eca[cat, 2],
                                       mode="markers", name="catalytic",
                                       marker=dict(size=16, color=CAT,
                                                   line=dict(color="#111827", width=1.5)),
                                       text=[hover[i] for i in cat], hoverinfo="text"))
    else:  # Residues
        marker = dict(size=11, color=spec["colors"],
                      line=dict(color="#111827", width=1))
        if spec["numeric"]:
            marker.update(colorscale=spec["colorscale"], cmin=spec["cmin"],
                          cmax=spec["cmax"],
                          colorbar=dict(title=spec["bar_title"]))
        fig.add_trace(go.Scatter3d(x=eca[:, 0], y=eca[:, 1], z=eca[:, 2], mode="markers",
                                   name="residues (Cα components)", marker=marker,
                                   text=hover, hoverinfo="text"))
        _legend_traces(fig, spec["legend"])

    # selected component highlight + labels
    fig.add_trace(go.Scatter3d(x=[eca[selected, 0]], y=[eca[selected, 1]],
                               z=[eca[selected, 2]], mode="markers",
                               name=f"selected {AA3.get(seq[selected],'')}{int(P['nums'][selected])}",
                               marker=dict(size=20, color="rgba(255,212,0,0.35)",
                                           line=dict(color="#b58900", width=3)),
                               hoverinfo="skip"))
    if show_labels:
        lab_idx = sorted(set([selected] + [i for i in P["catalytic"] if 0 <= i < L]))
        fig.add_trace(go.Scatter3d(
            x=eca[lab_idx, 0], y=eca[lab_idx, 1], z=eca[lab_idx, 2] + 2.2,
            mode="text", name="labels", hoverinfo="skip",
            text=[f"{AA3.get(seq[i],'')}{int(P['nums'][i])}" for i in lab_idx],
            textfont=dict(size=16, color="#0b1e3f")))
    return studio_layout(fig, allpts)


def parse_fixed(text, nums):
    """Fixed positions: comma list of residue numbers / ranges, display numbering."""
    fixed = []
    num_to_idx = {int(n): i for i, n in enumerate(nums)}
    for tok in re.split(r"[,\s]+", text.strip()):
        if not tok: continue
        m = re.fullmatch(r"(\d+)-(\d+)", tok)
        if m:
            fixed += [num_to_idx[n] for n in range(int(m.group(1)), int(m.group(2))+1)
                      if n in num_to_idx]
        elif tok.isdigit() and int(tok) in num_to_idx:
            fixed.append(num_to_idx[int(tok)])
    return sorted(set(fixed))


def additive_ddg(design, P):
    """(total ΔΔG or None, n_mutations) via pc.additive_ddg_checked with
    the protein's probs_source tag — the same single checked path as the
    mutation explorer. None when withheld (own-GNN log-odds, or a
    non-standard residue the head cannot score)."""
    n = sum(1 for wt, mut in zip(P["seq"], design) if wt != mut)
    if any(wt != mut and (wt not in AA or mut not in AA)
           for wt, mut in zip(P["seq"], design)):
        return None, n
    res = fi.safe_load("additive_ddg", lambda: pc.additive_ddg_checked(
        P["seq"], design, P["probs"], np.asarray(P["neigh"], dtype=float),
        log_odds_source=P.get("probs_source", "unknown"), cas=P.get("ca")))
    if not res.ok:
        return None, n
    pred = res.value
    return (pred.value if pred.available else None), n


def fmt_ddg(dd, nd=2):
    return "unavailable — source mismatch" if dd is None else round(dd, nd)


# Evidence categories: green verified / blue model / yellow heuristic / grey unavailable
EVIDENCE = {"verified": ("#1a9850", "● VERIFIED — measured"),
            "model": ("#2456d6", "● MODEL — trained prediction"),
            "heuristic": ("#b58900", "● HEURISTIC — assumed / approximate"),
            "unavailable": ("#6b7280", "● UNAVAILABLE — withheld")}


def provenance_card(col, title, category, rows, warning=None):
    colour, badge = EVIDENCE[category]
    body = "".join(f"<p><b>{k}:</b> {v}</p>" for k, v in rows)
    warn = (f'<p style="background:#fff3cd;border:1px solid #d9a400;border-radius:8px;'
            f'padding:8px 10px"><b>⚠ {warning}</b></p>') if warning else ""
    with col:
        st.markdown(f'<div class="prov" style="border-left:8px solid {colour}">'
                    f"<h3>{title}</h3>"
                    f'<p><span class="ev" style="background:{colour}">{badge}</span></p>'
                    f"{warn}{body}</div>", unsafe_allow_html=True)


def provenance_cards(P, selected):
    """Model/version/training/benchmark/confidence/OOD/limitations for the
    three prediction families, with evidence-category colours."""
    st.subheader("Prediction provenance — where every number comes from")
    st.caption("Evidence colours: 🟢 green = verified/measured · 🔵 blue = trained "
               "model prediction · 🟡 yellow = heuristic/assumed · ⚪ grey = "
               "unavailable/withheld. A blue number is a prediction, not a measurement.")
    c1, c2, c3 = st.columns(3)
    p_top = float(P["probs"][selected].max())
    if ddg_allowed(P):
        provenance_card(c1, "Inverse-folding probabilities p(AA | backbone)", "model", [
            ("Model / version", "ProteinMPNN vanilla v_48_020, unconditional "
             "probabilities precomputed for the library"),
            ("Training data", "Pretrained on PDB backbones (upstream ProteinMPNN); "
             "not retrained here"),
            ("Benchmark", f"this protein top-1 recovery {P['recovery']*100:.1f}%; "
             "Round-4 L1: ProteinMPNN kept-residue (pLDDT≥70) top-1 43.5%, "
             "isotonic ECE 0.0050, 90% abstention accuracy at 19% coverage "
             "(3,223 proteins / 657,942 residues evaluated)"),
            ("Confidence", f"selected residue p(top AA) = {p_top:.2f}; probabilities "
             "are per-position, positions do not condition on each other here"),
            ("Out-of-distribution", "AlphaFold-predicted backbone; no ligand, partner "
             "chain, membrane or PTM context; PDB pretraining makes absolute "
             "recovery optimistic"),
            ("Limitations", "Shape compatibility only — not function, expression, "
             "or folding kinetics")])
        provenance_card(c2, "Mutation ΔΔG (L3 stability head)", "model", [
            ("Model / version", "L3 stability MLP v2, 3-seed ensemble, 98 rich "
             "features (ProteinMPNN distribution + chemistry + burial/neighbours); "
             "NumPy export stability_mlp_v2.npz (ridge ρ=0.700 is fallback only)"),
            ("Training data", "Tsuboyama et al. mega-scale stability: 202 train "
             "proteins / 178,828 single mutations, protein-cluster split"),
            ("Benchmark", "held-out Spearman ρ = 0.744 (62 proteins / 59,375 "
             "mutations), external FireProt ρ = 0.629; held-out RMSE 0.81 kcal/mol"),
            ("Confidence", "no per-prediction interval is computed — treat as a "
             "ranking score; MLP almost never predicts ΔΔG<−0.5 (tail compression)"),
            ("Out-of-distribution", "trained on small domains (~40–72 aa, proteolysis "
             "assay); calibration degrades on large natural proteins"),
            ("Limitations", "single mutations only; no epistasis, indels, interface, "
             "pH or temperature dependence. ΔΔG < 0 = stabilising")])
    else:
        provenance_card(c1, "Inverse-folding probabilities p(AA | backbone)", "model", [
            ("Model / version", "Apon's own message-passing GNN, NumPy inference "
             "in-app (ProteinMPNN needs PyTorch, unavailable on this cloud)"),
            ("Training data", "Round-6 GNN v4 (v3 geometry encoder + autoregressive "
             "neighbour-identity decoder ensemble): 3,223 proteins / "
             "657,942 residues, cluster-level split (harder than "
             "protein-level); 33 node / 65 edge backbone-geometry "
             "features, hidden 128, 4 layers, neighbour-subset TTA; decoder "
             "commits confident positions round by round from backbone "
             "alone; in-app NumPy parity-verified vs PyTorch)"),
            ("Benchmark", "GNN v4 28.6% top-1 / 67.5% top-5 on the "
             "cluster-split test (v3 was 23.8% / 60.5%; "
             "paired gain +4.8 pp) — still far below "
             f"ProteinMPNN; this protein top-1 recovery {P['recovery']*100:.1f}%"),
            ("Confidence", f"selected residue p(top AA) = {p_top:.2f}; weak model, "
             "so probabilities are soft — read rankings, not exact values"),
            ("Out-of-distribution", "any fold family unlike the training set; "
             "experimental/uploaded structures reduced to one chain — "
             "ligands/partners are shown in the pocket view but are not "
             "inputs to the GNN"),
            ("Limitations", "direction geometry helps but this is a student-scale "
             "model; library proteins (ProteinMPNN) are the reliable route")])
        provenance_card(c2, "Mutation ΔΔG (L3 stability head)", "unavailable", [
            ("Model / version", "L3 stability MLP v2 — NOT run for this protein"),
            ("Training data", "head was trained with ProteinMPNN v_48_020 "
             "log-odds as its key input feature"),
            ("Benchmark", "ρ = 0.744 held-out applies only with ProteinMPNN "
             "log-odds inputs"),
            ("Confidence", "none claimed here"),
            ("Out-of-distribution", "this protein's probabilities come from Apon's "
             "GNN, a different model with different log-odds scale/calibration"),
            ("Limitations", "substituting GNN log-odds into the head would produce "
             "a number with no validated meaning")],
            warning="ΔΔG withheld: source mismatch. The L3 head requires "
                    "ProteinMPNN log-odds; this protein uses own-GNN probabilities. "
                    "Load the protein from the library for ΔΔG, or wait for a head "
                    "retrained/calibrated on GNN log-odds.")
    provenance_card(c3, "Design scores (design studio)", "heuristic", [
        ("Model / version", "mean log p(design AA) under the probabilities above; "
         "identity to wild type; additive ΔΔG sum where available"),
        ("Training data", "none — scores are computed from the inverse-folding "
         "probabilities, not a separately trained design model"),
        ("Benchmark", "no folding/experimental validation of sampled designs; "
         "precomputed ProteinMPNN designs (library, where present) are "
         "autoregressive and stronger than in-app independent sampling"),
        ("Confidence", "relative ranking within one backbone only"),
        ("Out-of-distribution", "high sampling temperature, many simultaneous "
         "mutations (epistasis ignored by additive ΔΔG)"),
        ("Limitations", "designed sequences are computational candidates — they "
         "need folding validation (AlphaFold/ESMFold) and experiments before "
         "anyone calls them proteins")])


def sequence_html(P, selected):
    """Sequence in blocks of 10 (rows of 50), selected residue highlighted,
    catalytic underlined red. Display only — selection sync is via the
    slider / picker / search controls sharing Streamlit session state."""
    seq, nums = P["seq"], P["nums"]
    cat = set(P["catalytic"])
    rows = []
    for start in range(0, len(seq), 50):
        end = min(start + 50, len(seq))
        groups = []
        for g in range(start, end, 10):
            spans = "".join(
                f'<span class="res{" sel" if i == selected else ""}'
                f'{" cat" if i in cat else ""}" '
                f'title="{AA3.get(seq[i], "")}{int(nums[i])}">{seq[i]}</span>'
                for i in range(g, min(g + 10, end)))
            groups.append(spans)
        rows.append(f'<div class="seqrow"><span class="seqnum">'
                    f'{int(nums[start]):>4}</span>  ' + " ".join(groups) +
                    f'  <span class="seqnum">{int(nums[end - 1])}</span></div>')
    return '<div class="seqbox">' + "".join(rows) + "</div>"

# ---------------- hero + generalized input workspace ----------------
st.markdown("""<div class="hero"><h1>🧬 Protein Inverse-Folding Platform</h1>
<p><b>Shape in, amino acids out — for as many proteins as possible.</b>
Pick from the curated library, search UniProt by name/gene/organism and choose the
right candidate yourself, load a UniProt / PDB / AlphaFold ID directly, upload a
structure (PDB/mmCIF) or FASTA file, or paste a sequence. Rotate the real molecular
surface, inspect every residue, test mutations, and <b>create new protein
sequences</b> in the design studio. Library probabilities are ProteinMPNN
(probs_source=proteinmpnn); live-fetched/uploaded structures use Apon's own GNN
(probs_source=own_gnn, labelled, weaker) because ProteinMPNN needs PyTorch, which
this cloud cannot reliably run — so ΔΔG is withheld there rather than computed
from mismatched log-odds. Sequence-only input is analysed as a sequence; this
platform does not fold arbitrary sequences.</p></div>""", unsafe_allow_html=True)

MODE_LIBRARY = "📚 Library (curated proteins)"
MODE_SEARCH = "🔎 Search UniProt (name / gene / organism)"
MODE_DIRECT = "🆔 Direct ID (UniProt / PDB / AlphaFold)"
MODE_UPLOAD = "⬆️ Upload structure or FASTA"
MODE_PASTE = "✏️ Paste sequence / FASTA"
mode = st.radio("Protein source",
                [MODE_LIBRARY, MODE_SEARCH, MODE_DIRECT, MODE_UPLOAD, MODE_PASTE],
                horizontal=True)

P = None
try:
    if mode == MODE_LIBRARY:
        index = library_index()
        labels = [f"{m['name']} — {m['organism']} ({m['accession']}, {m['length']} aa)"
                  for m in index]
        choice = st.selectbox(f"Choose a protein ({len(index)} in library)", labels)
        P = load_library(index[labels.index(choice)]["accession"])

    elif mode == MODE_SEARCH:
        st.caption("Search UniProt, then **choose** the candidate yourself — "
                   "the platform never auto-picks a hit, because the same "
                   "name/gene exists in many organisms. Fetching loads the "
                   "chosen accession's AlphaFold DB model.")
        f1, f2, f3 = st.columns(3)
        s_name = f1.text_input("Protein name (e.g. insulin, lactoferrin)", "",
                               key="search_name")
        s_gene = f2.text_input("Gene (e.g. INS, TP53)", "", key="search_gene")
        s_org = f3.text_input("Organism (e.g. Homo sapiens)", "",
                              key="search_organism")
        s_reviewed = st.checkbox("Reviewed (Swiss-Prot) only", False,
                                 key="search_reviewed")
        if st.button("Search UniProt", key="search_go"):
            if not (s_name.strip() or s_gene.strip() or s_org.strip()):
                st.warning("Enter at least one of protein name, gene, or organism.")
            else:
                try:
                    with st.spinner("Searching UniProt…"):
                        candidates = pc.search_uniprot_candidates(
                            name=s_name.strip() or None,
                            gene=s_gene.strip() or None,
                            organism=s_org.strip() or None,
                            reviewed_only=bool(s_reviewed))
                    st.session_state["search_candidates"] = candidates
                    st.session_state.pop("search_af_record", None)
                except Exception as e:
                    st.error(f"UniProt search failed: {e}")
        candidates = st.session_state.get("search_candidates")
        if candidates is not None:
            if not candidates:
                st.warning("No UniProt candidates for that search. Loosen the "
                           "name/gene/organism fields and search again.")
            else:
                labels = [c.disambiguation_label() for c in candidates]
                choice = st.selectbox(
                    f"UniProt candidates ({len(candidates)}) — choose one "
                    "(nothing is auto-selected)", labels, index=None,
                    placeholder="Choose the correct protein…",
                    key="search_choice")
                chosen = (candidates[labels.index(choice)]
                          if choice is not None else None)
                if chosen is not None:
                    st.caption(
                        f"Chosen: **{chosen.name or chosen.accession}** · "
                        f"accession {chosen.accession}"
                        + (f" · gene {chosen.gene}" if chosen.gene else "")
                        + (f" · {chosen.organism}" if chosen.organism else "")
                        + (f" · {chosen.length} aa" if chosen.length else "")
                        + (" · reviewed" if chosen.reviewed else " · unreviewed")
                        + f" · evidence: {chosen.evidence.value} (UniProt)")
                    render_warnings(chosen.warnings)
                if st.button("Fetch AlphaFold structure for chosen candidate",
                             key="search_fetch", disabled=chosen is None):
                    fetch_alphafold_into("search", chosen.accession)
        else:
            st.info("Fill in name, gene and/or organism, then Search UniProt. "
                    "Every AlphaFold protein is reachable this way.")
        if st.session_state.get("search_af_record") is not None:
            P = build_P_from_af_record("search",
                                       st.session_state["search_af_record"])

    elif mode == MODE_DIRECT:
        st.caption("Load by exact identifier. UniProt accession shows the "
                   "sequence record first (then offers its AlphaFold model); "
                   "PDB ID fetches the experimental RCSB structure "
                   "(B-factor labelled, ligands preserved for the pocket "
                   "view); AlphaFold accession fetches the predicted model "
                   "(pLDDT labelled).")
        d1, d2, d3 = st.columns(3)
        uni_acc = d1.text_input("UniProt accession (e.g. P01308)", "",
                                key="direct_uniprot")
        pdb_id = d2.text_input("PDB ID (e.g. 1LYZ)", "", key="direct_pdb")
        af_acc = d3.text_input("AlphaFold / UniProt accession (e.g. P00698)", "",
                               key="direct_alphafold")
        b1, b2, b3 = st.columns(3)
        if b1.button("Fetch UniProt record", key="direct_uniprot_go"):
            try:
                with st.spinner("Fetching UniProt record…"):
                    st.session_state["direct_uniprot_record"] = \
                        pc.fetch_uniprot_accession(uni_acc.strip())
            except Exception as e:
                st.error(f"Could not fetch UniProt accession "
                         f"{uni_acc.strip()!r}: {e}")
        if b2.button("Fetch RCSB structure", key="direct_pdb_go"):
            try:
                with st.spinner("Fetching RCSB PDB structure…"):
                    st.session_state["direct_rcsb_record"] = \
                        pc.fetch_rcsb_structure(pdb_id.strip())
                st.session_state["direct_active"] = "rcsb"
            except Exception as e:
                st.error(f"Could not fetch PDB ID {pdb_id.strip()!r}: {e}")
        if b3.button("Fetch AlphaFold structure", key="direct_af_go"):
            if fetch_alphafold_into("direct", af_acc.strip().upper()):
                st.session_state["direct_active"] = "af"
        uni_record = st.session_state.get("direct_uniprot_record")
        if uni_record is not None:
            fetch_acc = render_protein_record(uni_record, "direct_uniprot")
            if fetch_acc and fetch_alphafold_into("direct", fetch_acc):
                st.session_state["direct_active"] = "af"
        active = st.session_state.get("direct_active")
        if active == "rcsb" and st.session_state.get("direct_rcsb_record") is not None:
            record = st.session_state["direct_rcsb_record"]
            pid = record.provenance.source_id or pdb_id.strip().upper()
            chain = record.default_chain().chain_id
            if len(record.chain_ids) > 1:
                chain = st.selectbox("Chain", record.chain_ids,
                                     index=record.chain_ids.index(chain),
                                     key="direct_rcsb_chain")
                st.caption(f"{len(record.chain_ids)} chains in {pid} "
                           f"({', '.join(record.chain_ids)}); one chain is "
                           "modelled at a time — ligands from all chains "
                           "stay in the quality report and pocket view.")
            r1, r2 = st.columns(2)
            lo = r1.number_input("Residue range start (0 = full)", 0, 100000, 0,
                                 key="direct_rcsb_lo")
            hi = r2.number_input("Residue range end (0 = full)", 0, 100000, 0,
                                 key="direct_rcsb_hi")
            P = cached_P(
                f"rcsb|{pid}|{chain}|{int(lo)}|{int(hi)}",
                lambda: process_structure_record(
                    record, chain=chain, lo=int(lo) or None,
                    hi=int(hi) or None,
                    name=record.title or f"PDB {pid}", accession=pid,
                    source=("RCSB PDB experimental structure (external; "
                            "confidence column is B-factor, not pLDDT) · "
                            "Apon GNN v4 probabilities (own_gnn, "
                            "28.6% top-1 cluster-held-out)"),
                    source_kind="rcsb", structure_filename=f"{pid}.pdb",
                    download_note=("Reconstructed PDB from the parsed RCSB "
                                   "coordinates (selected chain/range, "
                                   "ligands as HETATM); the original "
                                   "mmCIF is at files.rcsb.org.")))
        elif active == "af" and st.session_state.get("direct_af_record") is not None:
            P = build_P_from_af_record("direct",
                                       st.session_state["direct_af_record"])
        elif uni_record is None:
            st.info("Enter an identifier and fetch it. Nothing is fetched "
                    "until you press a fetch button.")

    elif mode == MODE_UPLOAD:
        up = st.file_uploader(
            "Upload a structure (.pdb/.ent/.cif/.mmcif) or sequence "
            "(.fasta/.fa/.faa/.txt) file — max 25 MB, uncompressed text",
            type=["pdb", "ent", "cif", "mmcif", "fasta", "fa", "faa", "txt"],
            key="upload_file")
        if up is None:
            st.info("Upload an experimental or predicted structure, or a "
                    "FASTA file. Structures are parsed with all chains, "
                    "ligands, altlocs and missing atoms reported — nothing "
                    "silently dropped. FASTA is shown as a sequence record "
                    "(with an AlphaFold lookup offer if the header carries "
                    "a UniProt accession).")
        else:
            data = up.getvalue()
            digest = hashlib.sha256(data).hexdigest()[:16]
            if st.session_state.get("upload_digest") != digest:
                st.session_state["upload_digest"] = digest
                st.session_state.pop("upload_af_record", None)
            try:
                loaded = pc.load_input_bytes(data, filename=up.name)
            except pc.InputValidationError as e:
                st.error(f"That file could not be used: {e}")
                loaded = None
            if isinstance(loaded, pc.StructureRecord):
                record = loaded
                chain = record.default_chain().chain_id
                if len(record.chain_ids) > 1:
                    chain = st.selectbox("Chain", record.chain_ids,
                                         index=record.chain_ids.index(chain),
                                         key="upload_chain")
                    st.caption(f"{len(record.chain_ids)} chains in the file "
                               f"({', '.join(record.chain_ids)}); one chain "
                               "is modelled at a time.")
                r1, r2 = st.columns(2)
                lo = r1.number_input("Residue range start (0 = full)", 0,
                                     100000, 0, key="upload_lo")
                hi = r2.number_input("Residue range end (0 = full)", 0,
                                     100000, 0, key="upload_hi")
                stem = os.path.splitext(up.name)[0] or "upload"
                P = cached_P(
                    f"upload|{digest}|{chain}|{int(lo)}|{int(hi)}",
                    lambda: process_structure_record(
                        record, chain=chain, lo=int(lo) or None,
                        hi=int(hi) or None,
                        name=record.title or up.name, accession=stem,
                        source=(f"Uploaded {record.format} file · Apon GNN v4 "
                                "probabilities (own_gnn, 28.6% top-1 "
                                "cluster-held-out)"),
                        source_kind="upload",
                        structure_text=data.decode("utf-8", "replace"),
                        structure_filename=up.name,
                        structure_mime=("chemical/x-mmcif"
                                        if record.format == "mmcif"
                                        else "chemical/x-pdb"),
                        download_note=("Original uploaded file (full file — "
                                       "chain/range selection in this view "
                                       "may show only part of it).")))
            elif loaded is not None:
                records = loaded
                chosen = records[0]
                if len(records) > 1:
                    labels = [r.disambiguation_label() for r in records]
                    choice = st.selectbox(
                        f"FASTA records in file ({len(records)}) — choose one",
                        labels, key="upload_record_choice")
                    chosen = records[labels.index(choice)]
                fetch_acc = render_protein_record(chosen, "upload_seq")
                if fetch_acc:
                    fetch_alphafold_into("upload", fetch_acc)
                if st.session_state.get("upload_af_record") is not None:
                    P = build_P_from_af_record(
                        "upload", st.session_state["upload_af_record"],
                        source_kind="upload")
    else:  # MODE_PASTE
        st.caption("Paste a raw amino-acid sequence or FASTA (one or more "
                   "records). It is validated and shown as a sequence "
                   "record with stats; a structure is only loaded if the "
                   "header carries a UniProt accession with an AlphaFold "
                   "model — arbitrary sequences are not folded here.")
        paste_text = st.text_area(
            "Sequence or FASTA", "", height=180, key="paste_text",
            placeholder=">sp|P00698|LYSC_CHICK Lysozyme C OS=Gallus gallus\n"
                        "KVFGRCELAAAMKRHGLDNYRGYSLGNWVCAAKFESNFNTQATNRNTDGSTDYGILQINSR…\n"
                        "…or paste a raw sequence with no header")
        if st.button("Validate sequence", key="paste_go"):
            try:
                st.session_state["paste_records"] = \
                    pc.parse_sequence_input(paste_text)
                st.session_state.pop("paste_af_record", None)
            except Exception as e:
                st.session_state.pop("paste_records", None)
                st.error(f"That sequence could not be used: {e}")
        records = st.session_state.get("paste_records")
        if records:
            chosen = records[0]
            if len(records) > 1:
                labels = [r.disambiguation_label() for r in records]
                choice = st.selectbox(
                    f"FASTA records pasted ({len(records)}) — choose one",
                    labels, key="paste_record_choice")
                chosen = records[labels.index(choice)]
            fetch_acc = render_protein_record(chosen, "paste_seq")
            if fetch_acc:
                fetch_alphafold_into("paste", fetch_acc)
            if st.session_state.get("paste_af_record") is not None:
                P = build_P_from_af_record(
                    "paste", st.session_state["paste_af_record"],
                    source_kind="upload")
        else:
            st.info("Paste a sequence or FASTA above, then Validate sequence.")
except pc.InputValidationError as e:
    st.error(f"Could not load that protein: {e}")
except Exception as e:
    st.error(f"Could not load that protein: {e}")

if P is None:
    st.stop()


# ---------------- protein header + metrics ----------------
st.header(f"{P['name']}  ·  {P['accession']}" + (f"  ·  {P['organism']}" if P.get("organism") else ""))
st.caption(P["source"] + (f"  ·  {P['note']}" if P.get("note") else ""))
m1, m2, m3, m4 = st.columns(4)
m1.metric("Length", f"{len(P['seq'])} aa")
m2.metric("Top-1 recovery (shape only)", f"{P['recovery']*100:.1f}%")
core = P["neigh"] >= 18; surf = P["neigh"] < 12
pred_aa = np.array([AA[i] for i in P["probs"].argmax(1)])
wt_arr = np.array(list(P["seq"]))
m3.metric("Core / surface recovery",
          f"{(pred_aa[core]==wt_arr[core]).mean()*100:.0f}% / {(pred_aa[surf]==wt_arr[surf]).mean()*100:.0f}%"
          if core.any() and surf.any() else "—")
conf_kind = confidence_label(P)
m4.metric(f"Mean {conf_kind}", f"{np.mean(P['plddt']):.0f}")
if P.get("confidence_source") == "B-factor":
    st.caption("Experimental B-factors (Å², higher = more thermal motion / "
               "disorder — opposite direction from pLDDT). Labelled B-factor "
               "because this structure came from RCSB PDB.")
elif P.get("confidence_source") == "unknown":
    st.caption("B-factor column of unknown origin: experimental B-factor "
               "(Å², higher = more mobile) or, for an AlphaFold model, "
               "pLDDT (higher = more confident). The uploaded file does "
               "not say which, so it is not labelled pLDDT.")
render_quality_provenance(P)
# Download structure: original uploaded text when we have it, a clearly
# labelled reconstruction from parsed coordinates for fetched records,
# disabled with explanation for library assets (no atom names stored).
fasta_text = f">{P['accession']} {P['name']}\n" + "\n".join(
    P["seq"][i:i + 60] for i in range(0, len(P["seq"]), 60)) + "\n"
dl1, dl2, dl3 = st.columns(3)
if P.get("structure_text"):
    dl1.download_button("⬇ Download structure (original file)",
                        P["structure_text"],
                        file_name=P.get("structure_filename")
                        or f"{P['accession']}.pdb",
                        mime=P.get("structure_mime", "chemical/x-pdb"))
    dl1.caption(P.get("download_note") or "Original uploaded file.")
elif P.get("atom_name"):
    dl1.download_button("⬇ Download structure (reconstructed PDB)",
                        write_pdb_text(P),
                        file_name=P.get("structure_filename")
                        or f"{P['accession']}.pdb", mime="chemical/x-pdb")
    dl1.caption(P.get("download_note")
                or "Reconstructed from parsed coordinates.")
else:
    dl1.download_button("⬇ Download structure (PDB) — not stored for library",
                        "", file_name=f"{P['accession']}.pdb", disabled=True)
    dl1.caption("Library assets store coordinates, mesh and probabilities, not "
                "the original PDB text or atom names, so an honest PDB cannot "
                "be reconstructed here. Download the FASTA, or load the same "
                "accession via Direct ID / Search and download its structure.")
dl2.download_button("⬇ Download sequence (FASTA)", fasta_text,
                    file_name=f"{P['accession']}.fasta")
# Companion figure export (not a viewer in the lab): a .pml script that
# opens this structure with the lab's burial colouring in PyMOL or
# PyMOLish Studio. Selected residue only if session state is for THIS
# protein (sel_pid formula matches the sequence-viewer sync below).
_sel_pos = st.session_state.get("sel_pos")
_sel_index = (_sel_pos - 1 if isinstance(_sel_pos, int)
              and st.session_state.get("sel_pid")
              == f"{P['accession']}|{len(P['seq'])}|{P.get('source_kind', '')}"
              and 1 <= _sel_pos <= len(P["seq"]) else None)
dl3.download_button(
    "⬇ PyMOL / PyMOLish script (.pml)",
    build_pml(P["accession"], P["name"], P["seq"], P["nums"], P["neigh"],
              structure_filename=P.get("structure_filename")
              or f"{P['accession']}.pdb",
              selected_index=_sel_index),
    file_name=f"{P['accession']}_burial.pml", mime="text/plain")
dl3.caption("Opens this structure with the lab's burial colouring in "
            "PyMOL / [PyMOLish Studio](https://github.com/adrian-jasinski/"
            "pymolish-studio) for publication figures — put the downloaded "
            "structure file next to the .pml, then `pymol file.pml`. "
            "[Browser demo](https://adrian-jasinski.github.io/pymolish-wasm/).")

if P["accession"] == "P00698":
    left, right = st.columns([3, 2])
    with left:
        _img = fi.optional_asset(os.path.join(ASSETS, "lysozyme_shape_angle.png"), "lysozyme render")
        if _img.ok:
            st.image(_img.value,
                     caption="Blender render (Cycles, real shadows): space-filling lysozyme.")
    with right:
        _vid = fi.optional_asset(os.path.join(ASSETS, "lysozyme_turntable.mp4"), "lysozyme turntable")
        if _vid.ok:
            st.video(_vid.value)
            st.caption("Blender turntable.")

# ---------------- interactive 3D ----------------
st.header("Interactive environment")
REPRESENTATIONS = ["Surface", "Cartoon ribbon (approx. secondary structure)",
                   "Backbone", "Ball-and-stick (selected neighbourhood)",
                   "Ligand / pocket", "Residue network",
                   "Dissect components (explode + strings)"]


def _rep_changed():
    # Classic cartoon = secondary-structure colours; switching to the ribbon
    # sets the colour mode, the user can still change it afterwards.
    if str(st.session_state.get("representation", "")).startswith("Cartoon"):
        st.session_state["colour_mode"] = SS_MODE


rep = st.radio("Representation", REPRESENTATIONS, horizontal=True,
               key="representation", on_change=_rep_changed)
modes = colour_modes(P)
if st.session_state.get("colour_mode") not in modes:
    st.session_state["colour_mode"] = BURIAL_MODE
cmode = st.selectbox("Colour by", modes, key="colour_mode")
spec_note = residue_colours(P, cmode)["note"]

# --- sequence viewer + selection sync (slider / picker / search share state) ---
res_labels = [f"{AA3.get(P['seq'][i], '')}{int(P['nums'][i])} ({P['seq'][i]}, "
              f"position {i + 1})" for i in range(len(P["seq"]))]
default_sel = P["catalytic"][0] if P["catalytic"] else min(34, len(P["seq"]) - 1)
pid = f"{P['accession']}|{len(P['seq'])}|{P.get('source_kind', '')}"
if st.session_state.get("sel_pid") != pid:
    st.session_state.update(sel_pid=pid, sel_pos=default_sel + 1,
                            sel_pick=res_labels[default_sel], search_msg="")


def _sync_from_slider():
    st.session_state["sel_pick"] = res_labels[st.session_state["sel_pos"] - 1]


def _sync_from_pick():
    st.session_state["sel_pos"] = res_labels.index(st.session_state["sel_pick"]) + 1


def _step(delta):
    pos = min(len(P["seq"]), max(1, st.session_state["sel_pos"] + delta))
    st.session_state["sel_pos"] = pos
    st.session_state["sel_pick"] = res_labels[pos - 1]


def _do_search():
    q = str(st.session_state.get("residue_search", "")).strip()
    num_to_idx = {int(n): i for i, n in enumerate(P["nums"])}
    idx, msg = None, ""
    m = re.fullmatch(r"([A-Za-z]{1,3})?(\d+)", q)
    if m:
        num = int(m.group(2))
        if num not in num_to_idx:
            msg = f"No residue number {num} in the loaded chain."
        else:
            idx = num_to_idx[num]
            want = (m.group(1) or "").upper()
            if want and want not in (P["seq"][idx], AA3.get(P["seq"][idx], "")):
                msg = (f"Residue {num} is {AA3.get(P['seq'][idx], '')} "
                       f"({P['seq'][idx]}), not {want} — selected it anyway.")
                # keep idx: user asked for that number
    elif re.fullmatch(r"[A-Za-z]{3}", q):
        hits = [i for i, a in enumerate(P["seq"]) if AA3.get(a) == q.upper()]
        if hits:
            idx = hits[0]
            msg = (f"{len(hits)} {q.upper()} residues — selected the first "
                   f"({AA3.get(P['seq'][idx], '')}{int(P['nums'][idx])}); "
                   "add a number to pick a specific one.") if len(hits) > 1 else ""
        else:
            msg = f"No {q.upper()} in this sequence."
    elif q:
        msg = "Search by number (53), name+number (E53 or Glu53), or name (Glu)."
    if idx is not None:
        st.session_state["sel_pos"] = idx + 1
        st.session_state["sel_pick"] = res_labels[idx]
    st.session_state["search_msg"] = msg


st.subheader("Sequence")
selected = st.session_state["sel_pos"] - 1
st.markdown(sequence_html(P, selected), unsafe_allow_html=True)
st.caption("Blocks of 10, rows of 50; numbers are display residue numbers. "
           "Yellow = selected residue (synced with the 3D highlight)"
           + (", red underlined = catalytic." if P["catalytic"] else "."))
sc1, sc2 = st.columns([3, 2])
sc1.slider("Selected residue (position in loaded chain)", 1, len(P["seq"]),
           key="sel_pos", on_change=_sync_from_slider)
sc2.selectbox("Residue picker", res_labels, key="sel_pick",
              on_change=_sync_from_pick)
fc1, fc2, fc3, fc4 = st.columns([3, 1, 1, 1])
fc1.text_input("Find residue (53, E53, Glu53, or Glu)", key="residue_search")
fc2.button("Find residue", on_click=_do_search)
fc3.button("◀ Prev residue", on_click=_step, args=(-1,))
fc4.button("Next residue ▶", on_click=_step, args=(1,))
if st.session_state.get("search_msg"):
    st.warning(st.session_state["search_msg"])
selected = st.session_state["sel_pos"] - 1
st.caption(f"Selected: **{AA3.get(P['seq'][selected], '')}{int(P['nums'][selected])}** "
           f"({P['seq'][selected]}, position {selected + 1} of {len(P['seq'])}). "
           "Slider, picker, search and the sequence highlight all move together; "
           "the yellow marker in 3D is the same residue. (Clicking a letter in "
           "the sequence block itself is not wired back — Plotly/Streamlit has "
           "no click callback here; use search/picker.)")

if rep == "Surface":
    e1, e2 = st.columns(2)
    show_edges = e1.checkbox("Real-shape edges (dark outline)", False)
    edge_strength = e2.slider("Edge strength", 0, 100, 70)
    st.plotly_chart(shape_figure(P, selected, cmode, show_edges, edge_strength),
                    width="stretch")
    st.caption(f"{P['mesh_method']}, lit with shadow on the floor. {spec_note} "
               "Drag to rotate, scroll to zoom. Yellow atoms = selected residue. "
               "Hover the surface for residue names.")
elif rep.startswith("Cartoon"):
    st.plotly_chart(ribbon_figure(P, selected, cmode), width="stretch")
    ss = secondary_structure(P)
    st.caption("Cartoon-ish ribbon: spline tube through Cα, width by approximate "
               f"secondary structure ({ss.count('H')} helix / {ss.count('E')} strand / "
               f"{ss.count('C')} coil residues). {spec_note} "
               "This is a Cα-geometry heuristic, not DSSP — boundaries ±1–2 residues.")
elif rep == "Backbone":
    st.plotly_chart(backbone_figure(P, selected, cmode), width="stretch")
    st.caption(("N–Cα–C backbone trace; Cα markers coloured as selected. "
                if P.get("backbone") is not None else
                "Cα spline trace (library assets store no backbone atom names); "
                "markers coloured as selected. ") + spec_note)
elif rep.startswith("Ball-and-stick"):
    fig, nbrs = ballstick_figure(P, selected)
    st.plotly_chart(fig, width="stretch")
    st.caption(f"Ball-and-stick neighbourhood of "
               f"{AA3.get(P['seq'][selected], '')}{int(P['nums'][selected])}: "
               f"{len(nbrs)} residues (Cα ≤9 Å, nearest 14), bonds inferred by "
               "distance. " + ("Atom colours by element." if P.get("atom_el") else
               "Library assets have no element names, so atoms are coloured by "
               "amino-acid category."))
elif rep.startswith("Ligand"):
    fig, pocket, has_lig = ligand_figure(P, selected)
    st.plotly_chart(fig, width="stretch")
    if has_lig:
        names = ", ".join(f"{g['name']} {g.get('chain', '')}{g.get('num', '')}"
                          for g in P["ligands"])
        st.caption(f"Ligand(s): {names}. Red = {len(pocket)} pocket residues "
                   "within 5 Å of a ligand atom.")
    else:
        st.warning("No ligand data in the loaded structure — ligand/pocket view "
                   "unavailable. AlphaFold models and library assets carry no "
                   "ligands; load a PDB ID (RCSB) or upload a PDB/mmCIF with "
                   "HETATM ligand records to use this view. "
                   "Backbone context shown meanwhile.")
elif rep == "Residue network":
    st.plotly_chart(network_figure(P, cmode, selected), width="stretch")
    st.caption("The network the model sees: each residue is a node, edges connect "
               f"spatial neighbours <10 Å. {spec_note}")
else:  # Dissect
    explode = st.slider("Explode / dissect (%) — 0 = folded, 100 = fully peeled apart",
                        0, 100, 60)
    granularity = st.radio("Components", ["Residues", "Atoms", "Layers"],
                           horizontal=True)
    t1, t2, t3, t4 = st.columns(4)
    show_strings = t1.checkbox("Strings (backbone)", True)
    show_neigh = t2.checkbox("Neighbour strings <10 Å", True)
    show_ss = t3.checkbox("Disulfide bonds", True)
    show_labels = t4.checkbox("Labels (selected/catalytic)", True)
    g1, g2, g3 = st.columns(3)
    show_ghost = g1.checkbox("Surface ghost (original shape)", True)
    show_edges = g2.checkbox("Real-shape edges (dark outline)", True)
    edge_strength = g3.slider("Edge strength", 0, 100, 70)
    st.plotly_chart(dissect_figure(P, selected, explode=explode / 100.0,
                                   granularity=granularity, colour_mode=cmode,
                                   show_strings=show_strings,
                                   show_neighbours=show_neigh,
                                   show_disulfide=show_ss, show_ghost=show_ghost,
                                   show_labels=show_labels,
                                   show_edges=show_edges,
                                   edge_strength=edge_strength), width="stretch")
    ss_pairs = _disulfide_pairs(P)
    st.caption("Dissection: components separate radially from the centre — surface shell "
               "peels out most, middle layer less, core stays — while the thick blue "
               "backbone string, thin neighbour strings (<10 Å in the folded protein) and "
               f"magenta dashed disulfide strings ({len(ss_pairs)} found) keep them connected. "
               "Orange strings = selected residue's neighbours. The translucent ghost is "
               "the original molecular surface, outlined by dark navy real-shape edges "
               "(decimated mesh wireframe + crease/feature edges) so the true shape stays "
               "clearly visible against the light background as parts explode away — "
               "raise Edge strength for a denser, thicker outline. "
               f"{spec_note} Drag to rotate, scroll to zoom, hover any component. "
               + ("Atom colours are by element." if P.get("atom_el") else
                  "Library assets store atom coordinates without element names, so atoms "
                  "are coloured by burial layer."))

wt = P["seq"][selected]; probs_i = P["probs"][selected]
top_idx = np.argsort(probs_i)[::-1][:5]
_aa3_sel = (P["aa3"][selected] if P.get("aa3") else AA3.get(wt, "UNK"))
st.subheader(f"Residue {int(P['nums'][selected])}: {_aa3_sel} ({wt})")
a, b, c, d = st.columns(4)
a.metric("Neighbours <10 Å", int(P["neigh"][selected]))
b.metric(conf_kind, f"{P['plddt'][selected]:.0f}")
c.metric("Model top prediction", f"{AA[top_idx[0]]} ({probs_i[top_idx[0]]*100:.1f}%)")
d.metric("p(real amino acid)",
         f"{probs_i[AA.index(wt)]*100:.1f}%" if wt in AA
         else "n/a — non-standard residue")
st.bar_chart({f"{AA[i]} {NAMES[AA[i]]}": float(probs_i[i]) for i in top_idx})

provenance_cards(P, selected)

# ---------------- mutation explorer ----------------
st.header("Mutation explorer")
if ddg_allowed(P):
    st.caption("Predicted ΔΔG from the trained L3 stability MLP v2 (238,203 measured mutations; "
               "held-out Spearman ρ = 0.744, external FireProt ρ = 0.629). ΔΔG < 0 = stabilising. "
               "Ranking knob, not a stabilising-mutation finder. Environment sliders feed a separate "
               "exploratory burden index — assumed weights, not trained, not clinical.")
else:
    st.warning("⚠ ΔΔG unavailable for this protein — source mismatch: the L3 stability "
               "head was trained on ProteinMPNN log-odds, but this protein's "
               "probabilities come from Apon's own GNN. Showing a ΔΔG number here "
               "would be unvalidated, so it is withheld (see provenance card above). "
               "Log-odds and the exploratory burden index below still use the GNN "
               "probabilities and are labelled as such.")
mm1, mm2 = st.columns(2)
mut = mm1.selectbox("Replacement amino acid", list(AA), index=AA.index("A"),
                    format_func=lambda x: f"{x} — {NAMES[x]}")
origin = mm2.radio("Origin", ["DNA mutation", "Mistranslation (substitute molecule)"], horizontal=True)
s1, s2, s3 = st.columns(3)
temp = s1.slider("Temperature °C", 0, 100, 37)
ph = s2.slider("pH", 2.0, 12.0, 7.0, 0.1)
expr = s3.slider("Gene expression % (0 = silenced)", 0, 100, 100)
s4, s5 = st.columns(2)
ratio = s4.slider("Substitute : correct ratio", 0.0, 20.0, 1.0, 0.1)
proof = s5.slider("Proofreading / editing %", 0, 100, 95)
wt_standard = wt in AA
if not wt_standard:
    st.warning(f"Selected residue is non-standard ({_aa3_sel}, shown as "
               f"{wt}); 20-amino-acid models cannot score it, so log-odds "
               "and ΔΔG are unavailable here. The burden index below uses "
               "a neutral log-odds of 0 and is illustrative only.")
p_wt = max(probs_i[AA.index(wt)], 1e-9) if wt_standard else None
p_mut = max(probs_i[AA.index(mut)], 1e-9)
log_odds = math.log(p_mut/p_wt) if wt_standard else 0.0
similarity = (math.exp(-abs(AA.index(mut)-AA.index(wt))/8)
              if wt_standard else 0.5)
frac = 1.0 if origin.startswith("DNA") else (ratio*similarity*(1-proof/100))/(
    1+ratio*similarity*(1-proof/100))
env = 1+abs(temp-37)/60+abs(ph-7)/5
vuln = min(1.0, max(0.0, 0.5-log_odds/8+(int(P["neigh"][selected])-12)/60))
burden = min(100.0, 100*vuln*frac*(expr/100)*env)
x, y, z, w = st.columns(4)
if wt_standard:
    x.metric("log-odds log[p(mut)/p(real)]", f"{log_odds:.2f}",
             "shape rejects" if log_odds < -2 else "shape prefers real" if log_odds < 0 else "shape accepts")
else:
    x.metric("log-odds log[p(mut)/p(real)]", "Unavailable",
             "non-standard wild-type residue")
# One checked path: pc.predict_ddg_checked via ddg_prediction, tagged with
# probs_source. Unavailable (own_gnn / non-standard) shows no number.
ddg_pred = ddg_prediction(P, wt, mut, log_odds, int(P["neigh"][selected]), selected)
if ddg_pred.available:
    ddg = ddg_pred.value
    y.metric("Predicted ΔΔG (trained L3 head)", f"{ddg:+.2f} kcal/mol",
             "stabilising" if ddg < -0.5 else "destabilising" if ddg > 0.5 else "near-neutral")
else:
    y.metric("Predicted ΔΔG (trained L3 head)", "Unavailable",
             "source mismatch — own-GNN probs" if wt_standard
             else "non-standard residue")
z.metric("Copies carrying it", f"{frac*100:.2f}%")
w.metric("Exploratory burden index (assumed)", f"{burden:.1f} / 100")
st.progress(min(1.0, burden/100))
# L6 learned macro head (gene-held-out AUROC 0.846, NOT clinical) +
# L3 function/binding availability (measured, no exportable coefficients).
_macro_res = fi.safe_load("macro_score", lambda: macro_score(
    wt, mut,
    ddg_mlp=ddg_pred.value if ddg_pred.available else None,
    ddg_source=(ddg_pred.metadata or {}).get("head"),
    log_odds=log_odds, log_odds_source=P.get("probs_source"),
    burial_count=int(P["neigh"][selected]),
    plddt=(float(P["plddt"][selected])
           if P.get("confidence_source") == "pLDDT" else None),
    seq_length=len(P["seq"])))
mc1, mc2 = st.columns(2)
if _macro_res.ok and _macro_res.value.get("available"):
    mc1.metric("L6 macro score (learned, NOT clinical)",
               f"{_macro_res.value['score']:.3f}",
               "gene-held-out AUROC 0.846 [0.822, 0.873]")
else:
    _reason = (_macro_res.value.get("reason") if _macro_res.ok
               else _macro_res.message)
    mc1.metric("L6 macro score (learned, NOT clinical)", "Unavailable",
               str(_reason)[:80])
mc2.caption("L3 function head: measured ρ=0.431 (13 assays / 50,959 singles) "
            "but no exportable coefficients were saved — unavailable, not "
            "fabricated. L3 binding head: ρ=0.478 (96 complexes), likewise "
            "unavailable; interface context is required (no-interface ρ=0.237).")

# ---------------- design studio: create new proteins ----------------
st.header("🧪 Design studio — create new proteins")
st.caption("Design new amino-acid sequences for this backbone. "
           "Default: iterative masked refinement — independent start, then rounds remasking "
           "low-confidence positions and resampling with a heuristic neighbour-compatibility "
           "term (benchmarked vs independent sampling: mean logp −0.97 vs −1.01 at T=0.3, "
           "−1.28 vs −1.76 at T=1.0, at some diversity cost). This is NOT autoregressive "
           "ProteinMPNN sampling. Fixed residues are held at wild type. **Designed sequences "
           "are unvalidated candidates: no free no-key folding-validation API is currently "
           "available (ESMFold legacy API retired; AlphaFold Server/ColabFold are manual "
           "routes), so the self-consistency proxy below is NOT structure validation.**")

if P["designs"]:
    st.subheader("Precomputed ProteinMPNN designs for this backbone")
    rows = []
    for i, dseq in enumerate(P["designs"]):
        sc = pc.design_scores([dseq], P["seq"], P["probs"])[0]
        dd, nm = additive_ddg(dseq, P)
        rows.append(dict(design=i+1, identity_to_WT=f"{sc['identity']*100:.1f}%",
                         mutations=nm, mean_logp=round(sc["mean_logp"], 3),
                         approx_additive_ΔΔG=fmt_ddg(dd)))
    st.dataframe(rows, width="stretch")
    fasta = "".join(f">{P['accession']}_mpnn_design_{i+1}\n{d}\n"
                    for i, d in enumerate(P["designs"]))
    st.download_button("Download ProteinMPNN designs (FASTA)", fasta,
                       file_name=f"{P['accession']}_mpnn_designs.fasta")

st.subheader("Sample your own designs")
d1, d2, d3 = st.columns(3)
dtemp = d1.slider("Sampling temperature", 0.05, 2.0, 0.3, 0.05,
                  help="Low = conservative, close to model favourites. High = diverse, risky.")
ndesign = d2.slider("Number of designs", 1, 50, 10)
dseed = d3.number_input("Random seed", 0, 100000, 37)
fixed_text = st.text_input("Fixed residues (display numbers/ranges, e.g. 53,70 or 30-40; blank = none)", "")
dc1, dc2, dc3 = st.columns(3)
design_method = dc1.selectbox("Sampling method",
    ["Masked refinement (heuristic neighbour term)", "Independent positions"])
diversity_w = dc2.slider("Diversity weight (refinement)", 0.0, 4.0, 1.0, 0.5)
omit_text = dc3.text_input("Omit amino acids (e.g. C,M; blank = none)", "")
# Round-4 L4/L5 offset adjustments — design exploration only, ProteinMPNN
# probs only (offset tables were fitted on ProteinMPNN logits; applying
# them to own-GNN probs would be the same source mismatch as ΔΔG).
use_offsets = False
target_topt, loc_choice = 37, "none"
if ddg_allowed(P):
    use_offsets = st.checkbox(
        "Apply L4 temperature + L5 localization offsets to sampling "
        "(Round 4, exploration only — composition shift, not stability proof)",
        False)
    if use_offsets:
        o1, o2 = st.columns(2)
        target_topt = o1.slider("Design target temperature °C (L4)", 8, 100, 37)
        loc_choice = o2.selectbox("Localization prior (L5, surface residues)",
                                  ["none", "membrane", "secreted", "neither"])
        st.caption("L4: λ=0.75 burial-aware offsets, LOSO ΔNLL −0.00400 but "
                   "mesophiles hurt at pooled λ and leave-thermophiles-out fails — "
                   "hot-end exploration, not a thermostability guarantee. "
                   "L5: γ=0.5 pre-registered prior, Δlog-loss −0.00268 on 648 "
                   "human proteins. Scores below still use unadjusted probs.")
else:
    st.caption("L4/L5 sampling offsets unavailable here: offset tables were "
               "fitted on ProteinMPNN logits, this protein uses own-GNN probs.")

def _offset_probs():
    probs = np.asarray(P["probs"], float)
    if not use_offsets:
        return probs
    logp = np.log(np.clip(probs, 1e-12, None))
    neigh = np.asarray(P["neigh"], float)
    stratum = np.where(neigh >= 18, "core", np.where(neigh >= 12, "mid", "surface"))
    try:
        l4 = json.load(open(os.path.join(ASSETS, "l4_offset_tables.json")))
        lam = float(l4.get("lambda_median_loso", 0.75))
        for name in ("core", "mid", "surface"):
            beta = np.array([l4["beta"][name][a] for a in AA])
            zbar = float(l4["zbar"][name])
            mask = stratum == name
            logp[mask] += lam * beta * ((target_topt - 37) / 10.0 - zbar)
        if loc_choice != "none":
            l5 = json.load(open(os.path.join(ASSETS, "l5_offset_tables.json")))
            gamma = float(l5.get("gamma", 0.5))
            ratio = np.array([l5["loc_log_ratio"][loc_choice][a] for a in AA])
            logp[stratum == "surface"] += gamma * ratio
    except Exception as _e:
        st.warning(f"L4/L5 offsets could not be applied ({_e}); sampling "
                   "from unadjusted probabilities.")
        return probs
    logp -= logp.max(axis=1, keepdims=True)
    q = np.exp(logp)
    return q / q.sum(axis=1, keepdims=True)

if st.button("Generate designs"):
    fixed = parse_fixed(fixed_text, P["nums"])
    _omit = "".join(c for c in omit_text.upper() if c in AA)
    if design_method.startswith("Masked"):
        _res = fi.safe_load("design_refinement", lambda: de.sample_masked_refinement(
            _offset_probs(), P["seq"], n_designs=int(ndesign),
            temperature=float(dtemp), rounds=5, remask_fraction=0.25,
            remask_strategy="mixed", fixed=fixed, seed=int(dseed),
            ca=P["ca"], neighbour_weight=1.5,
            diversity_weight=float(diversity_w), omit_global=_omit,
            burial=P["neigh"], return_metadata=True))
        if _res.ok:
            designs, design_meta = _res.value
        else:
            st.warning(f"Refinement failed safely ({_res.message}); "
                       "falling back to independent sampling.")
            designs = pc.sample_designs(_offset_probs(), P["seq"], dtemp,
                                        int(ndesign), seed=int(dseed), fixed=fixed)
            design_meta = None
    else:
        designs = pc.sample_designs(_offset_probs(), P["seq"], dtemp,
                                    int(ndesign), seed=int(dseed), fixed=fixed)
        design_meta = None
    # Score once at generation time and cache rows in session state:
    # additive ΔΔG is the expensive part (~1-7 s/panel) and must not be
    # recomputed on every Streamlit rerun (Phase 7 profile).
    rows = []
    for i, dseq in enumerate(designs):
        sc = pc.design_scores([dseq], P["seq"], P["probs"])[0]
        dd, nm = additive_ddg(dseq, P)
        rows.append(dict(design=i+1, identity_to_WT=f"{sc['identity']*100:.1f}%",
                         mutations=nm, mean_logp=round(sc["mean_logp"], 3),
                         approx_additive_ΔΔG_kcal=fmt_ddg(dd), sequence=dseq))
    try:
        _cmp = de.comparison_table(designs, P["seq"], P["probs"],
                                   ca=P["ca"], burial=P["neigh"])
        _proxy = {r["sequence"]: r for r in _cmp}
        for r in rows:
            _pr = _proxy.get(r["sequence"], {})
            r["self_consistency_proxy_NOT_validation"] = round(
                float(_pr.get("self_consistency_proxy", float("nan"))), 3)
            r["neighbour_compatibility"] = round(
                float(_pr.get("neighbour_compatibility", float("nan"))), 3)
    except Exception:
        pass
    st.session_state["designs"] = (P["accession"], designs, fixed, rows, design_meta)
if st.session_state.get("designs", (None,))[0] == P["accession"]:
    _saved = st.session_state["designs"]
    _, designs, fixed = _saved[0], _saved[1], _saved[2]
    rows = _saved[3] if len(_saved) > 3 else []
    design_meta = _saved[4] if len(_saved) > 4 else None
    st.dataframe(rows, width="stretch")
    st.caption(f"Fixed residues held at wild type: {len(fixed)}. " + (
               "ΔΔG is an additive sum of single-mutation head predictions — "
               "epistasis ignored, treat as rough ranking only."
               if ddg_allowed(P) else
               "ΔΔG column is unavailable — own-GNN log-odds cannot feed "
               "the ProteinMPNN-trained head."))
    if design_meta:
        fasta = de.format_fasta(design_meta, wt=P["seq"], probs=P["probs"],
                                prefix=f"{P['accession']}_design",
                                include_wt=True)
    else:
        fasta = f">{P['accession']}_wildtype\n{P['seq']}\n" + "".join(
            f">{P['accession']}_design_{i+1} WARNING=unvalidated_candidate\n{d}\n"
            for i, d in enumerate(designs))
    st.download_button("Download designs + wild type (FASTA)", fasta,
                       file_name=f"{P['accession']}_designs.fasta")

st.subheader("Variant builder — mutate several positions at once")
st.caption("Format: E53A, D70N using display residue numbers. Scored with "
           "the same additive ΔΔG where available (library only).")
variant_text = st.text_input("Mutations (e.g. E53A,D70N)", "")
if variant_text.strip():
    seq_list = list(P["seq"]); applied, errors = [], []
    num_to_idx = {int(n): i for i, n in enumerate(P["nums"])}
    for tok in re.split(r"[,\s]+", variant_text.strip()):
        m = re.fullmatch(r"([A-Z])(\d+)([A-Z])", tok.upper())
        if not m or int(m.group(2)) not in num_to_idx or m.group(3) not in AA:
            errors.append(tok); continue
        i = num_to_idx[int(m.group(2))]
        if P["seq"][i] != m.group(1):
            errors.append(f"{tok} (wild type here is {P['seq'][i]})"); continue
        seq_list[i] = m.group(3); applied.append(tok.upper())
    if errors:
        st.warning("Not applied: " + ", ".join(errors))
    if applied:
        variant = "".join(seq_list)
        dd, nm = additive_ddg(variant, P)
        sc = pc.design_scores([variant], P["seq"], P["probs"])[0]
        v1, v2, v3 = st.columns(3)
        v1.metric("Mutations applied", nm)
        v2.metric("Approx. additive ΔΔG",
                  "Unavailable" if dd is None else f"{dd:+.2f} kcal/mol",
                  "source mismatch" if dd is None else None)
        v3.metric("Identity to WT", f"{sc['identity']*100:.1f}%")
        st.code(variant, language=None)
        st.download_button("Download variant (FASTA)",
                           f">{P['accession']}_variant_{'_'.join(applied)}\n{variant}\n",
                           file_name=f"{P['accession']}_variant.fasta")


# ---------------- seven layers ----------------
st.header("The seven layers — measured results")
layers = [
    ("L1 · Shape → amino acids", "done", "MEASURED",
     "Round 4/5 scale: 3,223 proteins, 657,942 residues (497,587 pLDDT≥70), 8 taxa, "
     "cluster-level split. Apon's GNN v4 (Round-5 geometry encoder with "
     "neighbour-subset TTA fixing a train/inference mismatch, plus a Round-6 "
     "autoregressive neighbour-identity decoder ensemble) reaches 28.6% top-1 / "
     "67.5% top-5 on the cluster-split test, up from v3's 23.8% / 60.5% "
     "(paired gain +4.8 pp, 95% CI [+4.4, +5.2]); v3 itself was up from v2's "
     "18.8% / 55.5% from geometry features. In-app NumPy weights are v4 "
     "(parity-verified vs PyTorch; ~6 s at the 1,500-residue cap). "
     "ProteinMPNN kept-residue top-1 43.5%, "
     "isotonic calibration ECE 0.0050, abstention 90% accuracy at 19% coverage. "
     "Family split is a k-mer cluster approximation, not MMseqs2.",
     "reliability_by_burial.png"),
    ("L2 · Binding sites & shape matching", "done", "MEASURED",
     "Round 4: 200 PDB complexes, 48,907 residues, 2,122 interface residues, 141 ligands. "
     "Interface recovery 62.6% ligand-on vs 47.2% backbone-only vs 58.6% shuffled-ligand; "
     "paired gain +15.3 pp, 95% CI [+13.2, +17.5], positive 164/200 — pocket shape/occupancy "
     "still dominates, element identity adds ~4 points. Pocket retrieval AUROC 0.903, "
     "deflated from 0.975 at n=48 — the small-sample number was optimistic.", None),
    ("L3 · Mutation", "trained", "TRAINED",
     "Stability MLP v2 on 238,203 measured mutations: Spearman ρ = 0.744 held-out, "
     "0.629 external FireProt — now wired into the mutation explorer above via NumPy "
     "export (ridge ρ = 0.700 fallback). Function head scaled to 13 ProteinGym assays / "
     "50,959 singles: mean per-assay ρ = 0.431 leave-one-assay-out (6% of ProteinGym). "
     "Binding head 96 SKEMPI complexes / 3,550 mutations: ρ = 0.478 grouped CV "
     "(harder composition than the earlier 0.506 subset). MLP almost never predicts "
     "strongly stabilising ΔΔG — ranking knob, not a stabilising finder.",
     "l3_mutation_head.png"),
    ("L4 · Environment", "null", "QUALIFIED NULL",
     "Round 4 decisive test: burial-aware temperature offsets on frozen ProteinMPNN "
     "logits, 1,755 proteins / 373,184 residues / 15 taxa (8–100 °C). Leave-one-species-out "
     "ΔNLL −0.00400, Pyrococcus 100 °C −0.0269 — signal survives on the strong base, "
     "concentrated at the hot end. But mesophiles are hurt at the pooled λ=0.75, and "
     "leave-all-thermophiles-out still fails (+0.00180): thermophile anchors in training "
     "are necessary. Design-studio temperature adjustment below is exploration only. "
     "pH needs compartment labels; pressure deferred.", "l4_figure.png"),
    ("L5 · mRNA / omics / mistranslation", "proto", "PROTOTYPE",
     "Round 4 confirmatory test: pre-registered localization prior (γ=0.5) on "
     "ProteinMPNN probabilities, 648 human proteins / 41,217 surface residues: "
     "Δlog-loss −0.00268, shuffled control +0.00019 — small but real. Expression effect "
     "tiny/provisional. Coding sequence remains banned as input (leakage 4.32 bits/position). "
     "Codon designer 3 hosts and L3-weighted mistranslation burden remain prototypes; "
     "annotation circularity not excluded.",
     "fig_L5_pause_and_burden.png"),
    ("L6 · Macroscopic effect", "proto", "PROTOTYPE",
     "Round 4: learned mixing weights, gene-held-out, 5,298 ClinVar variants / 78 genes: "
     "AUROC 0.846 [0.822, 0.873] (no-aggregation model, wired into mutation explorer) vs ΔΔG-alone 0.815. Aggregation term adds nothing once "
     "exposure/stability are in — the Round-1 aggregation failure is now quantified, not "
     "hidden. Research sanity check only, NOT clinical, no diagnostic claim.",
     None),
    ("L7 · Integrated instrument", "done", "MEASURED",
     "This app: multi-protein platform (library + UniProt search with disambiguation + direct UniProt/PDB/AlphaFold IDs + PDB/mmCIF/FASTA upload + pasted sequence), molecular surface, residue network, dissection view, mutation explorer wired to the trained L3 MLP v2 ΔΔG head through a source-checked path (ΔΔG withheld for own-GNN proteins), design studio with optional L4/L5 offset adjustments (exploration only), "
     "and every layer's Round 4 result with trained / measured / prototype / null labels kept visible. "
     "Each sublayer had to beat the one below it in a controlled test — off vs on vs shuffled — before "
     "being called real. Assumed-weight illustrations (burden index) are labelled as such and kept "
     "separate from trained outputs.", "lysozyme_shape_front.png"),
]
for i in range(0, len(layers), 2):
    cols = st.columns(2)
    for col, (title, badge, label, text, img) in zip(cols, layers[i:i + 2]):
        with col:
            st.markdown(f'<div class="card"><h3>{title} <span class="badge {badge}">{label}</span></h3>'
                        f"<p>{text}</p></div>", unsafe_allow_html=True)
            if img and os.path.exists(os.path.join(ASSETS, img)):
                st.image(os.path.join(ASSETS, img), width="stretch")

st.markdown("""<div class="card"><h3>Honest limits</h3><p>
AlphaFold structures are predictions, not experimental data. ProteinMPNN/LigandMPNN were pretrained on
PDB, so absolute recovery numbers are optimistic; condition differences are the informative part.
Round-4 splits are cluster/gene/complex-level where stated, but family split is a k-mer approximation and AlphaFold/ProteinMPNN pretraining leakage is disclosed, not eliminated. Nothing here is a clinical
predictor. Null results with clean controls count as success — that is what makes this research
instead of a demo.</p></div>""", unsafe_allow_html=True)
st.caption("Built layer by layer by Apon Biswas (bioengineering, Dalian University of Technology) with Muse. "
           "Data: AlphaFold DB, UniProt, RCSB PDB, Tsuboyama et al. Nature 2023, FireProtDB. "
           "Models: ProteinMPNN, LigandMPNN, plus Apon's own geometric model.")
