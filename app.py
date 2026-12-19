"""Seven-layer protein inverse-folding lab — Streamlit demo.

Shape in, amino acids out. Blender studio look: grey backdrop, white floor,
core blue / middle teal / surface orange / catalytic red.
Run: streamlit run app.py
"""
import json, math, os
import pandas  # fully initialise before plotly validators touch it (py3.14/pandas3)
import numpy as np
import streamlit as st
import plotly.graph_objects as go

HERE = os.path.dirname(os.path.abspath(__file__))
ASSETS = os.path.join(HERE, "assets")
CORE, MID, SURF, CAT = "#2456d6", "#0aa6a6", "#f5820b", "#e02318"
AA = "ACDEFGHIKLMNPQRSTVWY"
NAMES = dict(zip(AA, "Ala Cys Asp Glu Phe Gly His Ile Lys Leu Met Asn Pro Gln Arg Ser Thr Val Trp Tyr".split()))
VDW = {"C": 1.70, "N": 1.55, "O": 1.52, "S": 1.80}

st.set_page_config(page_title="Protein Inverse-Folding Lab", page_icon="🧬", layout="wide")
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


@st.cache_data
def load():
    residues = json.load(open(os.path.join(ASSETS, "lysozyme_residues.json")))
    probs = json.load(open(os.path.join(ASSETS, "residue_probs.json")))
    results = json.load(open(os.path.join(ASSETS, "results.json")))
    stability = json.load(open(os.path.join(ASSETS, "stability_head.json")))
    atoms = []
    for line in open(os.path.join(ASSETS, "lysozyme_mature.pdb")):
        if not line.startswith("ATOM"):
            continue
        el = line[76:78].strip() or line[12:16].strip()[0]
        if el == "H":
            continue
        atoms.append(dict(res=int(line[22:26]) - 19, atom=line[12:16].strip(), el=el,
                          x=float(line[30:38]), y=float(line[38:46]), z=float(line[46:54])))
    with np.load(os.path.join(ASSETS, "lysozyme_surface.npz")) as z:
        mesh = {k: z[k] for k in z.files}
    return residues, probs, results, atoms, stability, mesh


residues, probs, results, atoms, STABILITY, MESH = load()


def predict_ddg(wt, mut, mpnn_logodds, burial):
    """Trained L3 ridge stability head (assets/stability_head.json).

    ΔΔG of folding in kcal/mol; ΔΔG < 0 = stabilising, > 0 = destabilising.
    Held-out Spearman ρ = 0.700 (59,375 mutations / 62 proteins);
    external FireProt ρ = 0.601. Ranking knob, not a stabilising finder
    (precision 0.36 / recall 0.06 at ΔΔG < −0.5)."""
    if wt == mut:
        return 0.0
    chem = STABILITY["chemistry_tables"]
    hydro, vol, charge = (chem["kyte_doolittle_hydrophobicity"],
                          chem["zamyatnin_volume_A3"], chem["charge_pH7_approx"])
    alpha = chem["alphabet_order"]
    blosum = chem["blosum62_rows_in_alphabet_order"][alpha.index(wt)][alpha.index(mut)]
    d_charge = charge[mut] - charge[wt]
    d_hydro = hydro[mut] - hydro[wt]
    d_vol = (vol[mut] - vol[wt]) / 100.0
    feats = {
        "mpnn_logodds": mpnn_logodds, "d_charge": d_charge,
        "abs_d_charge": abs(d_charge), "d_hydro_KD": d_hydro,
        "abs_d_hydro_KD": abs(d_hydro), "d_vol_100": d_vol,
        "abs_d_vol_100": abs(d_vol), "blosum62": blosum,
        "to_pro": float(mut == "P"), "from_pro": float(wt == "P"),
        "to_gly": float(mut == "G"), "from_gly": float(wt == "G"),
        "cys_change": float((wt == "C") != (mut == "C")),
        "aromatic_change": float((wt in "FWY") != (mut in "FWY")),
        "burial_ca10": float(burial),
        "burial_x_d_hydro": burial * d_hydro,
        "burial_x_abs_d_charge": burial * abs(d_charge),
        "burial_x_mpnn_logodds": burial * mpnn_logodds,
    }
    # Standardised form from the JSON; algebraically identical to raw form
    # (verified max diff 5.55e-16 in the export).
    return STABILITY["intercept_train_mean_y"] + sum(
        f["standardised_coefficient"] * (feats[f["name"]] - f["train_mean"]) / f["train_sd"]
        for f in STABILITY["features"])
stats = results["stats"]


def burial_color(neigh, idx):
    if idx in (34, 51):  # Glu35, Asp52 mature numbering
        return CAT
    return CORE if neigh >= 18 else MID if neigh >= 12 else SURF


def studio_layout(fig, height=720):
    # Equal-length axis ranges centred on the protein: shape can never stretch.
    verts = MESH["verts"]
    centre = (verts.min(0) + verts.max(0)) / 2
    half = float((verts.max(0) - verts.min(0)).max()) / 2 + 3
    rng = [[float(centre[i] - half), float(centre[i] + half)] for i in range(3)]
    axis = lambda r: dict(visible=False, range=r, showbackground=False)
    fig.update_layout(height=height, margin=dict(l=0, r=0, t=10, b=0),
                      paper_bgcolor="#ffffff", font=dict(color="#111827", size=15),
                      scene=dict(xaxis=axis(rng[0]), yaxis=axis(rng[1]), zaxis=axis(rng[2]),
                                 aspectmode="manual", aspectratio=dict(x=1, y=1, z=1),
                                 bgcolor="#e8ecf1",
                                 camera=dict(eye=dict(x=1.35, y=-1.35, z=0.75))),
                      legend=dict(orientation="h", y=-0.02, font=dict(size=15, color="#111827")))
    return fig


def shape_figure(selected):
    """Real molecular surface: SDF + marching-cubes mesh (assets/lysozyme_surface.npz,
    generated by make_surface_mesh.py), lit Mesh3d with ground + projected shadow."""
    verts, faces, colors, v_res = (MESH["verts"], MESH["faces"],
                                   MESH["colors"], MESH["residue_idx"])
    fig = go.Figure()
    floor_z = float(verts[:, 2].min() - 2.5)
    # Ground plane
    gx = [float(verts[:, 0].min() - 6), float(verts[:, 0].max() + 6)]
    gy = [float(verts[:, 1].min() - 6), float(verts[:, 1].max() + 6)]
    fig.add_trace(go.Mesh3d(
        x=[gx[0], gx[1], gx[1], gx[0]], y=[gy[0], gy[0], gy[1], gy[1]],
        z=[floor_z] * 4, i=[0, 0], j=[1, 2], k=[2, 3],
        color="#f4f6f8", opacity=1.0, flatshading=True, hoverinfo="skip",
        lighting=dict(ambient=1.0, diffuse=0.0), showlegend=False, name="floor"))
    # Soft projected shadow: flattened, offset, transparent copy of the surface
    fig.add_trace(go.Mesh3d(
        x=verts[:, 0] + 2.0, y=verts[:, 1] + 2.0, z=np.full(len(verts), floor_z + 0.05),
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        color="#1a2433", opacity=0.22, flatshading=True, hoverinfo="skip",
        lighting=dict(ambient=1.0, diffuse=0.0), showlegend=False, name="shadow"))
    # Lit molecular surface, vertex colours by burial
    fig.add_trace(go.Mesh3d(
        x=verts[:, 0], y=verts[:, 1], z=verts[:, 2],
        i=faces[:, 0], j=faces[:, 1], k=faces[:, 2],
        vertexcolor=[f"rgb({r},{g},{b})" for r, g, b in colors],
        flatshading=False, opacity=1.0, name="molecular surface",
        lighting=dict(ambient=0.45, diffuse=0.95, specular=0.65,
                      roughness=0.35, fresnel=0.25),
        lightposition=dict(x=120, y=-80, z=160),
        text=[f'{residues[r]["aa3"]}{r+1}' for r in v_res],
        hoverinfo="text"))
    # Legend proxies for burial colours
    for c, label in [(CORE, "core"), (MID, "middle"), (SURF, "surface"),
                     (CAT, "catalytic Glu35/Asp52")]:
        fig.add_trace(go.Scatter3d(x=[None], y=[None], z=[None], mode="markers",
                                   name=label, marker=dict(size=12, color=c),
                                   hoverinfo="skip"))
    # Selected residue: its atoms as bright highlighted spheres on the surface
    sel = [a for a in atoms if a["res"] == selected]
    fig.add_trace(go.Scatter3d(
        x=[a["x"] for a in sel], y=[a["y"] for a in sel], z=[a["z"] for a in sel],
        mode="markers", name=f"selected {residues[selected]['aa3']}{selected+1}",
        marker=dict(size=13, color="#ffd400", opacity=0.95,
                    line=dict(color="#111827", width=2)),
        text=[f'{residues[selected]["aa3"]}{selected+1} {a["atom"]}' for a in sel],
        hoverinfo="text"))
    return studio_layout(fig)


def network_figure(mode, selected):
    cas = [r["atoms"]["CA"] for r in residues]
    ex, ey, ez = [], [], []
    for i, ci in enumerate(cas):
        for j in range(i + 2, len(cas)):
            if math.dist(ci, cas[j]) < 10:
                ex += [ci[0], cas[j][0], None]; ey += [ci[1], cas[j][1], None]; ez += [ci[2], cas[j][2], None]
    fig = go.Figure()
    fig.add_trace(go.Scatter3d(x=ex, y=ey, z=ez, mode="lines", name="neighbours <10 Å",
                               line=dict(color="rgba(25,55,120,0.55)", width=3), hoverinfo="skip"))
    fig.add_trace(go.Scatter3d(x=[c[0] for c in cas], y=[c[1] for c in cas], z=[c[2] for c in cas],
                               mode="lines", name="backbone", line=dict(color="#123a8f", width=9),
                               hoverinfo="skip"))
    if mode == "Match / mismatch":
        colors = ["#1a9850" if p["pred"] == p["aa"] else "#d73027" for p in probs]
    elif mode == "Model confidence":
        colors = [p["top"][0][1] for p in probs]
    else:
        colors = [burial_color(r["neighbors10"], i) for i, r in enumerate(residues)]
    marker = dict(size=11, color=colors, line=dict(color="#111827", width=1))
    if mode == "Model confidence":
        marker.update(colorscale="Blues", cmin=0, cmax=1, colorbar=dict(title="p(top AA)"))
    fig.add_trace(go.Scatter3d(
        x=[c[0] for c in cas], y=[c[1] for c in cas], z=[c[2] for c in cas],
        mode="markers", name="residues (Cα nodes)", marker=marker,
        text=[f'{p["aa3"]}{i+1}: real {p["aa"]}, predicted {p["pred"]} '
              f'({p["top"][0][1]*100:.0f}%), {residues[i]["neighbors10"]} neighbours'
              for i, p in enumerate(probs)], hoverinfo="text"))
    c = cas[selected]
    fig.add_trace(go.Scatter3d(x=[c[0]], y=[c[1]], z=[c[2]], mode="markers", name="selected",
                               marker=dict(size=19, color="#ffd400", line=dict(color="#111827", width=2)), hoverinfo="skip"))
    return studio_layout(fig)


# ---------------- hero ----------------
st.markdown("""<div class="hero"><h1>🧬 Seven-Layer Protein Inverse-Folding Lab</h1>
<p><b>Shape in, amino acids out.</b> AlphaFold gave the folded shape of lysozyme.
ProteinMPNN never saw the real sequence — it read only backbone geometry and designed
candidate sequences. Then we measured, layer by layer, what binding, mutation, environment,
mRNA/omics and macroscopic context actually add — with controls, and honest labels where a
layer is a prototype or a null result.</p></div>""", unsafe_allow_html=True)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Lysozyme recovery", f'{stats["meanRecovery"]}%', "20 designs, shape only")
c2.metric("Core vs surface", f'{stats["core"]}% / {stats["surface"]}%', "shape constrains the core")
c3.metric("Binding layer gain", "+17.0 pp", "48 complexes, ligand vs no ligand")
c4.metric("Mutation head v2", "ρ = 0.744", "238k mutations; wired ridge ρ = 0.700")

left, right = st.columns([3, 2])
with left:
    st.image(os.path.join(ASSETS, "lysozyme_shape_angle.png"),
             caption="Blender render (Cycles, real shadows): space-filling lysozyme — core blue, middle teal, surface orange, catalytic red.")
with right:
    st.video(os.path.join(ASSETS, "lysozyme_turntable.mp4"))
    st.caption("Blender turntable — watch the orange surface wrap the blue core.")
    st.image(os.path.join(ASSETS, "lysozyme_ribbon_front.png"),
             caption="Ribbon fold with Glu35 / Asp52 labelled.")

# ---------------- interactive 3D ----------------
st.header("Interactive environment")
view = st.radio("View", ["Molecular surface (real 3D shape)", "Residue network"],
                horizontal=True)
selected = st.slider("Selected residue (mature lysozyme numbering)", 1, 129, 35) - 1
if view.startswith("Molecular"):
    st.plotly_chart(shape_figure(selected), width="stretch")
    st.caption("True molecular surface mesh (marching cubes over all 1,001 atoms at van der Waals radius), ""lit with shadow on the floor, coloured by burial: core blue, middle teal, surface orange, catalytic red. ""Drag to rotate, scroll to zoom. Yellow atoms = selected residue. Hover the surface for residue names.")
else:
    mode = st.radio("Colour nodes by", ["Core vs surface", "Match / mismatch", "Model confidence"],
                    horizontal=True)
    st.plotly_chart(network_figure(mode, selected), width="stretch")
    st.caption("The network the model sees: each residue is a node, edges connect spatial neighbours <10 Å. Message passing lets each position learn whether it is core, surface, or interface.")

p, r = probs[selected], residues[selected]
st.subheader(f'Residue {selected+1}: {p["aa3"]} ({p["aa"]})')
a, b, c, d = st.columns(4)
a.metric("Neighbours <10 Å", r["neighbors10"])
b.metric("AlphaFold pLDDT", f'{r["plddt"]:.0f}')
c.metric("Model top prediction", f'{p["pred"]} ({p["top"][0][1]*100:.1f}%)')
d.metric("p(real amino acid)", f'{p["nativeProb"]*100:.1f}%')
st.bar_chart({f'{aa} {NAMES[aa]}': prob for aa, prob in p["top"]})

# ---------------- mutation explorer ----------------
st.header("Mutation explorer")
st.caption("ProteinMPNN log-odds are real model outputs, and predicted ΔΔG below comes from the "
           "trained L3 stability head (ridge, 238,203 measured mutations; held-out Spearman ρ = 0.700, "
           "external FireProt ρ = 0.601). ΔΔG < 0 = stabilising, ΔΔG > 0 = destabilising. It is a ranking "
           "knob, not a stabilising-mutation finder (precision 0.36 / recall 0.06). The environment sliders "
           "feed a separate exploratory burden index — assumed weights, not trained, not clinical.")
m1, m2 = st.columns(2)
mut = m1.selectbox("Replacement amino acid", list(AA), index=AA.index("A"),
                   format_func=lambda x: f"{x} — {NAMES[x]}")
mode = m2.radio("Origin", ["DNA mutation", "Mistranslation (substitute molecule)"], horizontal=True)
s1, s2, s3 = st.columns(3)
temp = s1.slider("Temperature °C", 0, 100, 37)
ph = s2.slider("pH", 2.0, 12.0, 7.0, 0.1)
expr = s3.slider("Gene expression % (0 = silenced)", 0, 100, 100)
s4, s5 = st.columns(2)
ratio = s4.slider("Substitute : correct ratio", 0.0, 20.0, 1.0, 0.1)
proof = s5.slider("Proofreading / editing %", 0, 100, 95)

p_wt = max(p["probs"][AA.index(p["aa"])], 1e-9)
p_mut = max(p["probs"][AA.index(mut)], 1e-9)
log_odds = math.log(p_mut / p_wt)
similarity = math.exp(-abs(AA.index(mut) - AA.index(p["aa"])) / 8)
frac = 1.0 if mode.startswith("DNA") else (ratio * similarity * (1 - proof / 100)) / (
    1 + ratio * similarity * (1 - proof / 100))
env = 1 + abs(temp - 37) / 60 + abs(ph - 7) / 5
vuln = min(1.0, max(0.0, 0.5 - log_odds / 8 + (r["neighbors10"] - 12) / 60))
burden = min(100.0, 100 * vuln * frac * (expr / 100) * env)
ddg = predict_ddg(p["aa"], mut, log_odds, r["neighbors10"])
x, y, z, w = st.columns(4)
x.metric("log-odds log[p(mut)/p(real)]", f"{log_odds:.2f}",
         "shape rejects" if log_odds < -2 else "shape prefers real" if log_odds < 0 else "shape accepts")
y.metric("Predicted ΔΔG (trained L3 head)", f"{ddg:+.2f} kcal/mol",
         "stabilising" if ddg < -0.5 else "destabilising" if ddg > 0.5 else "near-neutral")
z.metric("Copies carrying it", f"{frac*100:.2f}%")
w.metric("Exploratory burden index (assumed)", f"{burden:.1f} / 100")
st.progress(min(1.0, burden / 100))
st.caption(f"ΔΔG uses burial = {r['neighbors10']} Cα neighbours <10 Å and the ProteinMPNN log-odds above, "
           "plus chemistry features, through the exported trained coefficients "
           "(assets/stability_head.json). Single mutations only; no epistasis, indels, partner, pH or "
           "temperature dependence. The burden index beside it remains an assumed-weight illustration — "
           "do not merge the two numbers.")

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
     "This app: Blender shape, residue network, mutation explorer now wired to the trained L3 ΔΔG head, "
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
