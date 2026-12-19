# Round 4 — L4/L5 decisive tests at scale (Stream 4)

**User feedback addressed:** "layers are not trained with large datas as I
wanted". This round applies both layers to **frozen ProteinMPNN
unconditional log-probabilities** (the charter form, never tested before —
previous rounds used composition/linear testbeds), at the largest scale
the CPU-only VM allowed, with controls. Expanded directive incorporated:
per-layer MEGA files, connector files, and a design/creation evaluation.
GitHub/Streamlit are handled by the parent; `streamlit_app` was not edited.

Code/data: `~/workspace/protein-inverse-folding-lab/layers/round4/L4L5/`
(`mpnn_cache.py`, `manifests.py`, `download_l5.py`, `analyze_l4.py`,
`analyze_l5.py`, `export_offsets.py`, `design_eval.py`,
`PREREGISTRATION_L5.md`, `L4_MEGA.md`, `L5_MEGA.md`, `results/`,
resumable per-protein cache `cache_mpnn/` with 2,423 proteins).
Connectors: `~/workspace/protein-inverse-folding-lab/layers/round4/connectors/`
(`connector_L4_environment.md`, `connector_L5_mrna_omics.md`,
`connector_L4L5_to_L1.md` with JSON schema).

**Base model (both layers):** ProteinMPNN vanilla `v_48_020`, unconditional
p(aa|backbone), one forward pass, renormalised over 20 AA. Fast batched
featurisation validated against the official path: max |Δlogp| = 0.0 on
3 proteins. Residues kept at AlphaFold pLDDT ≥ 70; burial = Cα neighbours
within 10 Å (surface <12, mid 12–17, core ≥18).

## Headline answers

| Layer | Previous best (weak base) | Round 4 on frozen ProteinMPNN | Verdict |
|---|---|---|---|
| L4 temperature | Composition LOSO ΔNLL −0.0052 (1,895 prot, 402k res); Pyrococcus −0.0196 | **LOSO ΔNLL −0.00400 [−0.00462, −0.00336]**, 1,755 prot / 373,184 res, 15 taxa; Pyrococcus **−0.0269**; thermophiles −0.0123, hyperthermophiles −0.0192, **mesophiles +0.0034 (hurt)** | Signal survives on the strong base, concentrated at the hot end; mesophile harm at the pooled-optimal λ is the new problem to fix |
| L5 localization | Exploratory prior on linear base: 2.7784 vs 2.7818 (142 prot) | **Δlog-loss −0.00268 [−0.00388, −0.00143]** surface, 648 human prot / 41,217 surface res, pre-registered γ=0.5, k=200; shuffled +0.00019 | **Confirmatory by the pre-registered rule** — small but real on top of ProteinMPNN |
| L5 expression | Clean null (joint model, 142 prot) | Δ −0.00080 [−0.00164, −0.00026]; shuffled +0.00018; all-residue Δ −0.00006 | Tiny surface-only gain; much weaker than localization, treat as provisional |
| L5 both | — | Δ −0.00344 [−0.00494, −0.00219] | Best; roughly additive |

## 1. L4 — burial-aware temperature offsets on ProteinMPNN

**Data:** the full 15-taxa panel reused read-only (round-1 training cache +
round-2 cache): 1,903 proteins, 1,895 with ≥1 confident residue (same 8
skipped as Round 2). Analysis set balance-capped at 117 proteins/taxon
(minimum available, evenly spaced by length, so residue-weighted fitting
is not dominated by Human/Arabidopsis): **1,755 proteins, 373,184
residues**, Topt 8–100 °C (manifest + citations in `L4_MEGA.md`).
UniProt/AlphaFold CC BY 4.0.

**Model:** β[burial,aa] = residue-weighted slope of per-species
log-frequency vs z=(Topt−37)/10 on training species only (identical
estimator to Round 2); offset = λ·β·(z_test−z̄_train) added to MPNN
log-probs. λ ∈ {0,0.1,0.25,0.5,0.75,1.0} by **inner LOSO** (MPNN NLL on
inner held species, residue-weighted pooled). Shuffled-Topt control:
100 permutations/fold. Protein-bootstrap CIs (2,000).

**LOSO results** (λ=0.75 selected in **every** fold):

| Held out | Topt | MPNN base NLL (top-1) | ΔNLL [95% CI] | Shuffled mean±sd | Composition Δ (same residues, λ=0.75) |
|---|---:|---|---|---|---|
| Colwellia | 8 | 1.681 (46.6%) | **+0.00647** [+0.00406,+0.00900] | +0.00244±0.00305 | −0.00521 |
| Pseudoalteromonas | 15 | 1.661 (47.8%) | **+0.00365** [+0.00163,+0.00570] | +0.00154±0.00179 | −0.00595 |
| Arabidopsis | 22 | 1.798 (43.3%) | **+0.00635** [+0.00479,+0.00787] | +0.00086±0.00180 | −0.00439 |
| Yeast | 30 | 1.818 (42.5%) | **+0.00433** [+0.00301,+0.00567] | +0.00027±0.00222 | −0.00242 |
| Deinococcus | 30 | 1.595 (50.0%) | **+0.00201** [+0.00110,+0.00297] | 0.00000±0.00421 | −0.00270 |
| B. subtilis | 32.5 | 1.735 (45.4%) | **+0.00558** [+0.00479,+0.00647] | +0.00043±0.00203 | +0.00053 |
| Human | 37 | 1.789 (44.1%) | +0.00024 [−0.00059,+0.00107] | +0.00024±0.00037 | −0.00558 |
| E. coli | 37 | 1.630 (48.8%) | **−0.00076** [−0.00141,−0.00015] | +0.00015±0.00095 | −0.00480 |
| Geobacillus | 60 | 1.586 (50.4%) | **−0.00174** [−0.00230,−0.00119] | +0.00019±0.00117 | +0.00074 |
| Acetivibrio | 60 | 1.614 (49.2%) | **−0.00471** [−0.00522,−0.00421] | +0.00024±0.00214 | −0.00273 |
| Thermus | 70 | 1.497 (54.1%) | **−0.00357** [−0.00459,−0.00259] | +0.00052±0.00413 | +0.00224 |
| Thermotoga | 80 | 1.567 (51.0%) | **−0.01649** [−0.01767,−0.01527] | +0.00069±0.00615 | −0.01176 |
| Saccharolobus | 80 | 1.609 (49.2%) | **−0.01138** [−0.01315,−0.00928] | +0.00160±0.00787 | −0.00552 |
| Aquifex | 85 | 1.603 (50.1%) | **−0.02149** [−0.02329,−0.01984] | +0.00099±0.00983 | −0.01468 |
| Pyrococcus | 100 | 1.529 (52.6%) | **−0.02692** [−0.02894,−0.02482] | +0.00267±0.01362 | −0.01908 |

Pooled: base NLL 1.6437, top-1 48.46% → 48.55%; ΔNLL **−0.00400**
[−0.00462,−0.00336]. By burial: surface −0.00680 (103,787 res), mid
−0.00484, core −0.00095 — surface-led, as biology predicts.
Ablations (pooled Δ): global β (no burial) −0.00376 — burial specificity
adds only −0.00024 on the strong base (it added more on the composition
testbed; ProteinMPNN already knows burial); surface-only −0.00189;
core-only −0.00034; **wrong-temperature (37 °C) +0.00325** — the adapter
uses Topt, not just extra parameters; fixed λ=0.5 −0.00358, λ=1.0 −0.00351.

**The honest complication:** at the inner-LOSO-selected λ=0.75, every
mesophile/psychrophile except E. coli is *hurt*, while thermophiles gain
a lot. Per-species λ sweeps (in `l4_results.json`) show mesophile optima
near λ≈0.1–0.25 and thermophile optima ≥1.0: a single linear λ trades
cold-end harm for hot-end gain, and the residue-weighted inner objective
chooses the hot end. The composition model did not show this split
(pooled composition Δ on the same residues −0.00545, mesophiles mostly
helped) — because ProteinMPNN's PDB-trained prior is already
mesophile-flavoured, so pushing composition further at the cold end
overshoots. Next fix to test (exploratory, not claimed): λ scaled by
|z−z̄| or a saturating temperature response, selected by inner LOSO with
a species-mean (not residue-weighted) objective.

**Leave-all-thermophiles-out still fails** on the strong base: train on
8 taxa <60 °C, inner λ=0.25, test thermophiles pooled Δ **+0.00180**
[+0.00126,+0.00231], hurting 5/7 (only Geobacillus −0.00095 and Thermus
−0.00873 improve). Reverse (train thermophiles → test mesophiles) also
hurts pooled (+0.00243), unlike the composition testbed. Conclusion
unchanged and strengthened: **thermophile anchors in training are
necessary**; L4 interpolates and modestly extrapolates (Pyrococcus at
100 °C with training max 85 °C gains most), it does not invent
thermophily from mesophiles.

## 2. L5 — omics/localization prior on ProteinMPNN (pre-registered)

**Pre-registration:** `PREREGISTRATION_L5.md` written before downloading
the expanded set or scoring anything: γ=0.5, k=200, groups, splits,
controls, and decision rule fixed in advance.

**Data:** existing 142 human proteins + 520 new stride-sampled reviewed
human proteins (length 60–400; accession-sorted stride over the
9,706-protein pool with existing removed; all 520 AlphaFold downloads
succeeded) = 662; **648 usable** (14 dropped, no pLDDT≥70 residue),
**41,217 surface residues**, 117,029 all residues. Loc groups: membrane
264, secreted-nonmembrane 77, neither 307. UniProt context 662/662,
localization class 569/662, HPA expression joined 617/648 usable,
HPA immunofluorescence 387/648. Leakage rules enforced/asserted: no
coding sequence, no PTM-implying keywords (whitelist only), no topology
ranges, IDs join-keys only. Licences: UniProt/HPA/AlphaFold CC BY 4.0
(HPA consensus includes GTEx-derived data).

**Results** (5-fold protein CV ×3 seeds, surface primary; base MPNN
log-loss 2.2733, top-1 29.4% — vs weak linear base 2.7818 / 15.3%):

| Condition | Log-loss | Δ vs base [95% CI, seed-1 bootstrap] | Shuffled Δ (20 perms) |
|---|---|---|---|
| Localization γ=0.5 | 2.2706 | **−0.00268** [−0.00388,−0.00143] | +0.00019±0.00020 |
| Expression tertile γ=0.5 | 2.2725 | **−0.00080** [−0.00164,−0.00026] | +0.00018±0.00017 |
| Both | 2.2698 | **−0.00344** [−0.00494,−0.00219] | — |
| Loc γ=0.25 / γ=1.0 (sensitivity) | — | −0.00194 / −0.00052 | — |
| HPA-IF localization (secondary) | — | −0.00046 [−0.00125,+0.00034] | — |
| All-residue loc / expr | 1.8619 / 1.8626 (base 1.8627) | −0.00078 / −0.00006 | — |

By the pre-registered decision rule, **localization adds real signal on
top of ProteinMPNN** (Δ<0, CI excludes 0, shuffled ≥0). Top-1 barely
moves (29.43%→29.45%): this is probability-ranking, not argmax.
Expression's small surface gain is new vs the previous clean null, but
its all-residue delta is ~0 and the effect is 3× smaller than
localization — provisional. HPA-IF grouping (sequence-independent) gives
a smaller, CI-includes-0 delta, so part of the UniProt-annotation gain
may still be annotation re-encoding composition; the honest claim is
"localization context helps", not yet "independent omics evidence helps
by the full −0.0027". Heterogeneity warning: on the existing-142 subset
alone (141 usable) the loc delta is **+0.00072** (null/opposite) — the
gain is carried by the new stride sample; the old alphabetical-stride
sample is not representative, which is itself a finding about sampling.

## 3. Design / creation evaluation

`design_eval.py` → `results/design_eval.json`. Expected composition of
independent-position sampling from offset probs (all-species β, λ=0.75):
IVYWREL fraction rises monotonically with design Topt — 0.382 (8 °C) →
0.400 (37 °C) → 0.414 (60 °C) → 0.438 (100 °C); charged fraction
0.210 → 0.269. Native composition for reference: mesophiles IVYWREL
0.396, thermophiles 0.450 — so the offset moves sampled composition
about 60% of the way from mesophile-native to thermophile-native at
100 °C design, without overshooting. Sampled sequences (20 draws ×
200 proteins) match expectations (0.4372 vs 0.4377 at 100 °C).
L5: expected surface hydrophobic fraction membrane 0.323 vs secreted
0.299 vs neither 0.282 (base 0.302) — membrane-targeted design samples a
greasier surface, as intended.
**Limits:** independent-position sampling from unconditional probs is
not autoregressive ProteinMPNN design; composition shift is not a
stability/folding measurement; no new protein was validated. Creating
genuinely new thermostable/membrane proteins needs autoregressive
sampling with these offsets as biases + L3 stability scoring + experiment.

## 4. "Is it large data now?" — per sublayer, with numbers

- **L4:** 1,755 proteins / 373,184 residues / 15 taxa evaluated
  (1,895 / 402,409 available; balance cap stated). Same panel size as
  Round 2, but now on the strong base — the decisive change is the
  base model, not n. Not "all proteins": 15 taxa vs TEMPURA's 8,639
  strains. Scaling path: bulk Topt join + GC stratification.
- **L5-omics:** 648 human proteins / 41,217 surface residues — 4.6× the
  previous 142, above the 500 target, pre-registered. Not the human
  proteome (9,706 reviewed in length range; ~20k total).
- **L5.1 codon / L5.2 mistranslation:** unchanged this round (Kazusa
  tables are proteome-scale counts; designer still validated on one
  protein, burden still stability-only). See `L5_MEGA.md`.
- Compute honesty: ProteinMPNN caching 2,423 proteins took ~80 min wall
  under shared-CPU contention (1.5 CPU cgroup, parallel streams, two
  OOM kills); cache is resumable per protein in `cache_mpnn/`.

## 5. Limitations

1. L4 single-λ cold-end harm (above); linear-in-Topt vs saturating
   composition; GC/phylogeny/pH confounds; Topt approximations;
   AlphaFold sequence-derived structures.
2. L5 UniProt localization partly sequence-predicted; HPA-IF delta
   smaller and inconclusive; expression effect tiny/provisional;
   existing-142 subset heterogeneity; no homology clustering in folds;
   length 60–400 reviewed-only sampling.
3. Both: unconditional probs only (no autoregressive/conditional
   scoring); offsets fitted on composition/prior counts, not end-to-end;
   joint L4+L5 on one panel not tested (connector specifies the ladder).

## 6. Explain-back questions for Apon

1. L4 pooled Δ is −0.0040, yet 6 of 8 mesophiles are hurt at λ=0.75.
   How can both be true, what does the inner-LOSO objective reward, and
   what change to λ (or the objective) would you test next — and how
   would you keep that test honest?
2. Localization helped on 648 proteins (−0.0027) but not on the old
   142 subset (+0.0007), and HPA-IF grouping gave only −0.0005. Which
   of these three numbers do you trust most for "omics adds signal",
   and what experiment would separate annotation circularity from real
   context?
3. Designing at 100 °C moves sampled IVYWREL from 0.400 to 0.438
   (native thermophiles 0.450). Why is that not yet evidence the
   designed proteins would be thermostable, and what two measurements
   would you demand before calling one a created thermostable protein?

## Sources
UniProt REST (CC BY 4.0); AlphaFold DB (CC BY 4.0); Human Protein Atlas
TSVs (CC BY 4.0, hashes in `results/l5_download_stats.json`); Ensembl
REST; ProteinMPNN (Dauparas et al., *Science* 2022; vanilla v_48_020
weights in the lab clone); Topt citations per taxon in `L4_MEGA.md` /
`stage4b-more-taxa.md`; Kazusa (Nakamura et al., NAR 2000) for L5.1.
Previous rounds: `stage4b-more-taxa.md`, `stage5b-omics-reranker.md`,
`round3-L4L5-sublayers.md`.
