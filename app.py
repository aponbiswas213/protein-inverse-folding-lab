"""Seven-layer protein inverse-folding platform — Streamlit.

Multi-protein: curated library (ProteinMPNN probs precomputed) + any
AlphaFold/UniProt protein by search/accession + PDB upload (Apon GNN
NumPy inference). Design studio for creating new sequences.
Run: streamlit run app.py
"""
import json, math, os, re
import pandas  # fully initialise before plotly validators touch it (py3.14/pandas3)
import numpy as np
import streamlit as st
import plotly.graph_objects as go
import protein_core as pc

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
LIB = os.path.join(ASSETS, "library")
CORE, MID, SURF, CAT = "#2456d6", "#0aa6a6", "#f5820b", "#e02318"
AA = pc.AA
NAMES = dict(zip(AA, "Ala Cys Asp Glu Phe Gly His Ile Lys Leu Met Asn Pro Gln Arg Ser Thr Val Trp Tyr".split()))
AA3 = {v: k for k, v in pc.AA3.items() if len(k) == 3}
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
</style>""", unsafe_allow_html=True)

STABILITY = json.load(open(os.path.join(ASSETS, "stability_head.json")))
RESULTS = json.load(open(os.path.join(ASSETS, "results.json")))


def predict_ddg(wt, mut, mpnn_logodds, burial):
    """Trained L3 ridge stability head. ΔΔG<0 stabilising. Held-out ρ=0.700."""
    if wt == mut:
        return 0.0
    chem = STABILITY["chemistry_tables"]
    hydro, vol, charge = (chem["kyte_doolittle_hydrophobicity"],
                          chem["zamyatnin_volume_A3"], chem["charge_pH7_approx"])
    alpha = chem["alphabet_order"]
    blosum = chem["blosum62_rows_in_alphabet_order"][alpha.index(wt)][alpha.index(mut)]
    d_charge, d_hydro = charge[mut]-charge[wt], hydro[mut]-hydro[wt]
    d_vol = (vol[mut]-vol[wt])/100.0
    feats = {"mpnn_logodds": mpnn_logodds, "d_charge": d_charge,
             "abs_d_charge": abs(d_charge), "d_hydro_KD": d_hydro,
             "abs_d_hydro_KD": abs(d_hydro), "d_vol_100": d_vol,
             "abs_d_vol_100": abs(d_vol), "blosum62": blosum,
             "to_pro": float(mut=="P"), "from_pro": float(wt=="P"),
             "to_gly": float(mut=="G"), "from_gly": float(wt=="G"),
             "cys_change": float((wt=="C")!=(mut=="C")),
             "aromatic_change": float((wt in "FWY")!=(mut in "FWY")),
             "burial_ca10": float(burial), "burial_x_d_hydro": burial*d_hydro,
             "burial_x_abs_d_charge": burial*abs(d_charge),
             "burial_x_mpnn_logodds": burial*mpnn_logodds}
    return STABILITY["intercept_train_mean_y"] + sum(
        f["standardised_coefficient"]*(feats[f["name"]]-f["train_mean"])/f["train_sd"]
        for f in STABILITY["features"])


@st.cache_data
def library_index():
    return json.load(open(os.path.join(LIB, "index.json")))


@st.cache_data
def load_library(accession):
    meta = next(m for m in library_index() if m["accession"] == accession)
    with np.load(os.path.join(LIB, meta["file"])) as z:
        d = {k: z[k] for k in z.files}
    return dict(name=meta["name"], accession=accession, organism=meta["organism"],
                note=meta["note"], seq=meta["sequence"], nums=d["nums"],
                ca=d["ca"].astype(float), atoms=d["atoms"].astype(float),
                atom_res=d["atom_res"], probs=d["probs"].astype(float),
                plddt=d["plddt"].astype(float), neigh=d["neigh"],
                mesh=(d["verts"], d["faces"], d["colors"], d["residue_idx"]),
                mesh_method="marching-cubes molecular surface (precomputed)",
                catalytic=meta.get("catalytic", []), recovery=meta["recovery"],
                designs=meta.get("designs", []),
                source="Library · AlphaFold structure + ProteinMPNN unconditional probabilities (precomputed)")


@st.cache_data(show_spinner="Fetching AlphaFold model…")
def fetch_accession(accession):
    text, pred = pc.fetch_alphafold(accession)
    return text, {k: pred.get(k, "") for k in
                  ("uniprotAccession", "uniprotDescription", "organismScientificName", "entryId")}


@st.cache_data(show_spinner="Searching UniProt…")
def search_uniprot_cached(query):
    return pc.search_uniprot(query)


@st.cache_data(show_spinner="Building surface + predicting amino acids…")
def process_structure(text, chain, lo, hi, name, accession, source):
    parsed = pc.parse_pdb_text(text, chain=chain)
    if lo or hi:
        keep = [i for i, n in enumerate(parsed["nums"])
                if (not lo or n >= lo) and (not hi or n <= hi)]
        if len(keep) < 10:
            raise ValueError("Residue range leaves fewer than 10 residues.")
        # re-parse trimmed by masking: rebuild via subset of arrays is complex
        # for atoms; instead filter text lines by residue number.
        lines = []
        for line in text.splitlines():
            if line.startswith("ATOM"):
                try: num = int(line[22:26])
                except ValueError: continue
                if (lo and num < lo) or (hi and num > hi): continue
            lines.append(line)
        parsed = pc.parse_pdb_text("\n".join(lines), chain=chain)
    if len(parsed["seq"]) > MAX_LEN:
        raise ValueError(f"Protein has {len(parsed['seq'])} residues — platform cap is "
                         f"{MAX_LEN} for interactive surface/prediction. Use the residue-range "
                         "boxes to load a domain (e.g. 1–800) instead.")
    probs = pc.gnn_probs(parsed)
    verts, faces, colors, v_res, method = pc.surface_mesh(parsed)
    pred = "".join(AA[i] for i in probs.argmax(1))
    recovery = float(np.mean([a == b for a, b in zip(pred, parsed["seq"])]))
    return dict(name=name, accession=accession, organism="", note="",
                seq=parsed["seq"], nums=parsed["nums"], ca=parsed["ca"],
                atoms=parsed["atoms"], atom_res=parsed["atom_res"], probs=probs,
                plddt=parsed["plddt"], neigh=parsed["neigh"],
                mesh=(verts, faces, colors, v_res), mesh_method=method,
                catalytic=[], recovery=recovery, designs=[],
                chains=parsed["chains"], chain=parsed["chain"], source=source)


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


def shape_figure(P, selected):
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
    fig.add_trace(go.Mesh3d(x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
                            i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
                            vertexcolor=[f"rgb({r},{g},{b})" for r, g, b in colors],
                            flatshading=False, name="molecular surface",
                            lighting=dict(ambient=0.45, diffuse=0.95, specular=0.65,
                                          roughness=0.35, fresnel=0.25),
                            lightposition=dict(x=120, y=-80, z=160),
                            text=[f'{AA3.get(P["seq"][r], "")}{int(P["nums"][r])}' for r in v_res],
                            hoverinfo="text"))
    for c, label in [(CORE, "core"), (MID, "middle"), (SURF, "surface")] + \
                    ([(CAT, "catalytic")] if P["catalytic"] else []):
        fig.add_trace(go.Scatter3d(x=[None], y=[None], z=[None], mode="markers",
                                   name=label, marker=dict(size=12, color=c), hoverinfo="skip"))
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
    if mode == "Match / mismatch":
        colors = ["#1a9850" if pred[i] == seq[i] else "#d73027" for i in range(len(seq))]
    elif mode == "Model confidence":
        colors = list(probs.max(1))
    else:
        colors = [burial_color(P["neigh"][i], i, P["catalytic"]) for i in range(len(seq))]
    marker = dict(size=10, color=colors, line=dict(color="#111827", width=1))
    if mode == "Model confidence":
        marker.update(colorscale="Blues", cmin=0, cmax=1, colorbar=dict(title="p(top AA)"))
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
    total, n = 0.0, 0
    for i, (wt, mut) in enumerate(zip(P["seq"], design)):
        if wt != mut:
            lo = math.log(max(P["probs"][i, AA.index(mut)], 1e-9) /
                          max(P["probs"][i, AA.index(wt)], 1e-9))
            total += predict_ddg(wt, mut, lo, int(P["neigh"][i])); n += 1
    return total, n

# ---------------- hero + protein picker ----------------
st.markdown("""<div class="hero"><h1>🧬 Protein Inverse-Folding Platform</h1>
<p><b>Shape in, amino acids out — for as many proteins as possible.</b>
Pick from the curated library, search <b>any</b> protein in UniProt/AlphaFold by name or
accession, or upload your own PDB. Rotate the real molecular surface, inspect every residue,
test mutations with a trained stability head, and <b>create new protein sequences</b> in the
design studio. Library probabilities are ProteinMPNN; live-fetched/uploaded proteins use
Apon's own GNN (labelled, weaker) because ProteinMPNN needs PyTorch, which this cloud
cannot reliably run.</p></div>""", unsafe_allow_html=True)

mode = st.radio("Protein source",
                ["📚 Library (curated proteins)", "🔎 Search any protein (UniProt / AlphaFold)",
                 "⬆️ Upload PDB"], horizontal=True)

P = None
try:
    if mode.startswith("📚"):
        index = library_index()
        labels = [f"{m['name']} — {m['organism']} ({m['accession']}, {m['length']} aa)"
                  for m in index]
        choice = st.selectbox(f"Choose a protein ({len(index)} in library)", labels)
        P = load_library(index[labels.index(choice)]["accession"])
    elif mode.startswith("🔎"):
        c1, c2 = st.columns(2)
        query = c1.text_input("Search by name (e.g. insulin human, Cas9, lactoferrin)", "")
        accession = c2.text_input("…or UniProt accession directly (e.g. P01308)", "")
        acc = accession.strip().upper()
        if query.strip() and not acc:
            results = search_uniprot_cached(query.strip())
            if results:
                labels = [f"{r['name']} — {r['organism']} ({r['accession']}, {r['length']} aa"
                          f"{', reviewed' if r['reviewed'] else ''})" for r in results]
                choice = st.selectbox("UniProt results — pick one", labels)
                acc = results[labels.index(choice)]["accession"]
            else:
                st.warning("No UniProt results for that search.")
        if acc:
            r1, r2 = st.columns(2)
            lo = r1.number_input("Residue range start (0 = full protein)", 0, 100000, 0)
            hi = r2.number_input("Residue range end (0 = full protein)", 0, 100000, 0)
            text, pred = fetch_accession(acc)
            P = process_structure(text, None, int(lo) or None, int(hi) or None,
                                  pred.get("uniprotDescription") or acc, acc,
                                  "Live AlphaFold fetch · Apon GNN probabilities (19.8% top-1 held-out)")
            P["organism"] = pred.get("organismScientificName", "")
        else:
            st.info("Search a name or type an accession — every AlphaFold protein is reachable this way.")
    else:
        up = st.file_uploader("Upload a PDB file", type=["pdb", "ent", "txt"])
        if up is not None:
            text = up.getvalue().decode("utf-8", errors="ignore")
            parsed0 = pc.parse_pdb_text(text)
            chain = parsed0["chain"]
            if len(parsed0["chains"]) > 1:
                chain = st.selectbox("Chain", parsed0["chains"],
                                     index=parsed0["chains"].index(chain))
            r1, r2 = st.columns(2)
            lo = r1.number_input("Residue range start (0 = full)", 0, 100000, 0)
            hi = r2.number_input("Residue range end (0 = full)", 0, 100000, 0)
            P = process_structure(text, chain, int(lo) or None, int(hi) or None,
                                  up.name, "upload",
                                  "Uploaded PDB · Apon GNN probabilities (19.8% top-1 held-out)")
        else:
            st.info("Upload any PDB — experimental or predicted. First/largest chain by default.")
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
m4.metric("Mean pLDDT / B-factor", f"{np.mean(P['plddt']):.0f}")
with st.expander("Sequence"):
    st.code(P["seq"], language=None)

if P["accession"] == "P00698":
    left, right = st.columns([3, 2])
    with left:
        st.image(os.path.join(ASSETS, "lysozyme_shape_angle.png"),
                 caption="Blender render (Cycles, real shadows): space-filling lysozyme.")
    with right:
        st.video(os.path.join(ASSETS, "lysozyme_turntable.mp4"))
        st.caption("Blender turntable.")

# ---------------- interactive 3D ----------------
st.header("Interactive environment")
view = st.radio("View", ["Molecular surface (real 3D shape)", "Residue network"], horizontal=True)
default_sel = P["catalytic"][0] if P["catalytic"] else min(34, len(P["seq"])-1)
selected = st.slider("Selected residue (position in loaded chain)", 1, len(P["seq"]),
                     default_sel+1) - 1
if view.startswith("Molecular"):
    st.plotly_chart(shape_figure(P, selected), width="stretch")
    st.caption(f"{P['mesh_method']}, lit with shadow on the floor, coloured by burial: "
               "core blue, middle teal, surface orange" +
               (", catalytic red" if P["catalytic"] else "") +
               ". Drag to rotate, scroll to zoom. Yellow atoms = selected residue. "
               "Hover the surface for residue names.")
else:
    cmode = st.radio("Colour nodes by", ["Core vs surface", "Match / mismatch", "Model confidence"],
                     horizontal=True)
    st.plotly_chart(network_figure(P, cmode, selected), width="stretch")
    st.caption("The network the model sees: each residue is a node, edges connect spatial "
               "neighbours <10 Å.")

wt = P["seq"][selected]; probs_i = P["probs"][selected]
top_idx = np.argsort(probs_i)[::-1][:5]
st.subheader(f"Residue {int(P['nums'][selected])}: {AA3.get(wt,'')} ({wt})")
a, b, c, d = st.columns(4)
a.metric("Neighbours <10 Å", int(P["neigh"][selected]))
b.metric("pLDDT / B-factor", f"{P['plddt'][selected]:.0f}")
c.metric("Model top prediction", f"{AA[top_idx[0]]} ({probs_i[top_idx[0]]*100:.1f}%)")
d.metric("p(real amino acid)", f"{probs_i[AA.index(wt)]*100:.1f}%")
st.bar_chart({f"{AA[i]} {NAMES[AA[i]]}": float(probs_i[i]) for i in top_idx})

# ---------------- mutation explorer ----------------
st.header("Mutation explorer")
st.caption("Predicted ΔΔG from the trained L3 stability head (ridge, 238,203 measured mutations; "
           "held-out Spearman ρ = 0.700, external FireProt ρ = 0.601). ΔΔG < 0 = stabilising. "
           "Ranking knob, not a stabilising-mutation finder. Environment sliders feed a separate "
           "exploratory burden index — assumed weights, not trained, not clinical.")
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
p_wt = max(probs_i[AA.index(wt)], 1e-9); p_mut = max(probs_i[AA.index(mut)], 1e-9)
log_odds = math.log(p_mut/p_wt)
similarity = math.exp(-abs(AA.index(mut)-AA.index(wt))/8)
frac = 1.0 if origin.startswith("DNA") else (ratio*similarity*(1-proof/100))/(
    1+ratio*similarity*(1-proof/100))
env = 1+abs(temp-37)/60+abs(ph-7)/5
vuln = min(1.0, max(0.0, 0.5-log_odds/8+(int(P["neigh"][selected])-12)/60))
burden = min(100.0, 100*vuln*frac*(expr/100)*env)
ddg = predict_ddg(wt, mut, log_odds, int(P["neigh"][selected]))
x, y, z, w = st.columns(4)
x.metric("log-odds log[p(mut)/p(real)]", f"{log_odds:.2f}",
         "shape rejects" if log_odds < -2 else "shape prefers real" if log_odds < 0 else "shape accepts")
y.metric("Predicted ΔΔG (trained L3 head)", f"{ddg:+.2f} kcal/mol",
         "stabilising" if ddg < -0.5 else "destabilising" if ddg > 0.5 else "near-neutral")
z.metric("Copies carrying it", f"{frac*100:.2f}%")
w.metric("Exploratory burden index (assumed)", f"{burden:.1f} / 100")
st.progress(min(1.0, burden/100))

# ---------------- design studio: create new proteins ----------------
st.header("🧪 Design studio — create new proteins")
st.caption("Design new amino-acid sequences for this backbone. "
           "On-the-fly designs sample each position independently from p(amino acid | backbone) "
           "at your temperature — faster and works for any protein, but weaker than autoregressive "
           "sampling because positions do not condition on each other. Fixed residues are held at "
           "wild type. **Designed sequences are computational candidates: they need folding "
           "validation (AlphaFold/ESMFold) and experiments before anyone calls them proteins.**")

if P["designs"]:
    st.subheader("Precomputed ProteinMPNN designs for this backbone")
    rows = []
    for i, dseq in enumerate(P["designs"]):
        sc = pc.design_scores([dseq], P["seq"], P["probs"])[0]
        dd, nm = additive_ddg(dseq, P)
        rows.append(dict(design=i+1, identity_to_WT=f"{sc['identity']*100:.1f}%",
                         mutations=nm, mean_logp=round(sc["mean_logp"], 3),
                         approx_additive_ΔΔG=round(dd, 2)))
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
if st.button("Generate designs"):
    fixed = parse_fixed(fixed_text, P["nums"])
    designs = pc.sample_designs(P["probs"], P["seq"], dtemp, int(ndesign),
                                seed=int(dseed), fixed=fixed)
    st.session_state["designs"] = (P["accession"], designs, fixed)
if st.session_state.get("designs", (None,))[0] == P["accession"]:
    _, designs, fixed = st.session_state["designs"]
    rows = []
    for i, dseq in enumerate(designs):
        sc = pc.design_scores([dseq], P["seq"], P["probs"])[0]
        dd, nm = additive_ddg(dseq, P)
        rows.append(dict(design=i+1, identity_to_WT=f"{sc['identity']*100:.1f}%",
                         mutations=nm, mean_logp=round(sc["mean_logp"], 3),
                         approx_additive_ΔΔG_kcal=round(dd, 2), sequence=dseq))
    st.dataframe(rows, width="stretch")
    st.caption(f"Fixed residues held at wild type: {len(fixed)}. ΔΔG is an additive sum of "
               "single-mutation head predictions — epistasis ignored, treat as rough ranking only.")
    fasta = f">{P['accession']}_wildtype\n{P['seq']}\n" + "".join(
        f">{P['accession']}_design_{i+1}\n{d}\n" for i, d in enumerate(designs))
    st.download_button("Download designs + wild type (FASTA)", fasta,
                       file_name=f"{P['accession']}_designs.fasta")

st.subheader("Variant builder — mutate several positions at once")
st.caption("Format: E53A, D70N using display residue numbers. Scored with the same additive ΔΔG.")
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
        v2.metric("Approx. additive ΔΔG", f"{dd:+.2f} kcal/mol")
        v3.metric("Identity to WT", f"{sc['identity']*100:.1f}%")
        st.code(variant, language=None)
        st.download_button("Download variant (FASTA)",
                           f">{P['accession']}_variant_{'_'.join(applied)}\n{variant}\n",
                           file_name=f"{P['accession']}_variant.fasta")


# ---------------- seven layers ----------------
st.header("The seven layers — measured results")
layers = [
    ("L1 · Shape → amino acids", "done", "MEASURED",
     "Calibration at scale (Round 3): 320 proteins, 60,536 residues, 8 taxa — top-1 35.0%, ECE 0.0175; "
     "core 58.3% vs surface 23.4% recovery. Per-stratum isotonic calibration cuts ECE to 0.0028 "
     "(global temperature scaling does not beat uncalibrated). Abstention: 90% accuracy at 12.1% coverage. "
     "Apon's own models on 705 proteins / 145,257 residues: geometric MLP 18.8% top-1 held-out, "
     "neighbour-direction MLP 19.7%, message-passing GNN 19.8% top-1 / 55.5% top-5 — direction geometry "
     "is part of the missing signal, still far below ProteinMPNN. Splits are protein-level, not family-level.",
     "reliability_by_burial.png"),
    ("L2 · Binding sites & shape matching", "done", "MEASURED",
     "48 PDB protein–ligand complexes, 587 interface residues, same model/backbone: interface recovery "
     "65.5% with ligand vs 49.0% backbone-only vs 62.0% shuffled-ligand control; paired gain +17.0 pp, "
     "95% CI [+12.7, +21.4] — most of the gain is pocket shape/occupancy, element identity adds ~3–4 points. "
     "Pocket retrieval (same-ligand AUROC): shape 0.959, chemistry 0.944, combined 0.975. Ligand context "
     "raises accuracy but not calibration (ECE 0.047 vs 0.045).", None),
    ("L3 · Mutation", "trained", "TRAINED",
     "Stability head v2 (MLP-rich) on 238,203 measured mutations, same cluster split: Spearman 0.744 "
     "held-out, 0.629 external FireProt. The ridge head wired into the mutation explorer above: ρ = 0.700 "
     "held-out, 0.601 FireProt, vs 0.594 log-odds alone. Function head (ProteinGym DMS, leave-one-assay-out, "
     "5 assays): mean per-assay ρ = 0.410. Binding head (SKEMPI, grouped CV): ρ = 0.506, but 0.236 without "
     "interface geometry — partner context is not optional. Stabilising-tail specialist: PR-AUC 0.203, "
     "precision@500 0.416 — a shortlist tool, not a finder. Opposite ΔΔG sign conventions between datasets "
     "were caught and unit-checked.",
     "l3_mutation_head.png"),
    ("L4 · Environment", "null", "QUALIFIED NULL",
     "15 taxa, Topt 8–100 °C, 402,409 residues: leave-one-species-out now validates, including Pyrococcus "
     "at 100 °C held out (ΔNLL −0.0196) and Colwellia at 8 °C (−0.0043); pooled ΔNLL −0.0052 nats/residue, "
     "shuffled-Topt controls near zero. But leave-all-thermophiles-out still fails — the adapter interpolates "
     "and modestly extrapolates from thermophile anchors, it does not invent thermophily from mesophiles; "
     "Thermus itself is slightly hurt (+0.0018). Composition-only testbed, not yet offsets on ProteinMPNN "
     "logits. pH needs compartment labels; pressure deferred, no joinable dataset.", "l4_figure.png"),
    ("L5 · mRNA / omics / mistranslation", "proto", "PROTOTYPE",
     "Leakage harness: coding sequence leaks 4.32 bits/position, so it is banned as input; expression, "
     "localization and tRNA pools are legitimate context. Codon designer across E. coli / yeast / human: "
     "cross-host adaptation 0.51–0.82, pause sites preserved 4/7 in E. coli, 1/7 in yeast/human. "
     "Mistranslation burden with L3-derived damage weights: the old placeholder overstated stability damage "
     "~5–22×; negative controls exactly 0. Omics join on 142 human proteins: joint context model made "
     "held-out prediction worse; shrunk localization prior −0.0033 nats/residue (exploratory), expression "
     "clean null (CI includes 0), shuffled control +0.0012.",
     "fig_L5_pause_and_burden.png"),
    ("L6 · Macroscopic effect", "proto", "PROTOTYPE",
     "ClinVar panel, 3,197 variants / 40 genes: intrinsic aggregation propensity alone AUROC 0.421 — below "
     "coin-flip, pathogenic variants lower it on average. Coupling propensity × exposure: 0.669, and the "
     "amyloid I56T failure flips from −0.076 to +0.137. LoF composite 0.755, but −log-odds alone is 0.751, "
     "so the composite adds little. Pre-registered 325-variant panel: macro score 0.790, yet predicted ΔΔG "
     "alone 0.795 pooled — this layer is currently mostly the stability head re-packaged. Assumed weights, "
     "not trained, not clinical.",
     None),
    ("L7 · Integrated instrument", "done", "MEASURED",
     "This app: multi-protein platform (library + any AlphaFold/UniProt protein + PDB upload), molecular surface, residue network, mutation explorer wired to the trained L3 ΔΔG head, design studio for creating new sequences, "
     "and every layer's Round 2/3 result with trained / measured / prototype / null labels kept visible. "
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
Splits are protein/cluster-level, not yet full family-level everywhere. Nothing here is a clinical
predictor. Null results with clean controls count as success — that is what makes this research
instead of a demo.</p></div>""", unsafe_allow_html=True)
st.caption("Built layer by layer by Apon Biswas (bioengineering, Dalian University of Technology) with Muse. "
           "Data: AlphaFold DB, UniProt, RCSB PDB, Tsuboyama et al. Nature 2023, FireProtDB. "
           "Models: ProteinMPNN, LigandMPNN, plus Apon's own geometric model.")
