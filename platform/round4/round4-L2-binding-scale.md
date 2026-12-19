# Round 4 — L2 binding scale-up: 48 → 200 complexes

**Question:** does the ligand-context effect (round 3: 48 complexes,
interface recovery 65.5% ligand-on vs 49.0% off vs 62.0% shuffled, paired
+17.0 pp [+12.7, +21.4]) survive on a much larger, more diverse,
deduplicated set — including complexes released after LigandMPNN's
training era?

## Headlines

1. **Effect replicates at 200 complexes, slightly smaller, much tighter.**
   Interface recovery **62.6% ligand-on vs 47.2% atom-context-off vs
   58.6% shuffled-element** (2,122 interface residues analysed of 48,886).
   Paired per-protein ligand−noligand **+15.3 pp, 95% CI [+13.2, +17.5],
   positive in 164/200** (16 negative, 20 zero). CI width halved vs
   round 3 (4.3 vs 8.7 pp).
2. **Leakage-reduced stratum confirms it.** The 136 complexes first
   released ≥2023-01-01 alone: 61.6 / 46.8 / 57.1%, paired
   **+14.6 pp [+12.0, +17.4], 111/136 positive**. These structures
   post-date LigandMPNN training (homologues may still leak — see
   Limitations), so the effect is not only memorisation of classic
   complexes.
3. **Shape still dominates, chemistry increment now precise.**
   Shuffled−noligand +11.3 pp [+9.4, +13.3] (steric occupancy);
   ligand−shuffled **+4.0 pp [+2.9, +5.2], 123/200 positive** (element
   identity). Roughly 3/4 shape, 1/4 chemistry.
4. **Pocket retrieval deflates at scale — honestly.** Exact-ligand
   combined AUROC **0.903** (130 positive pairs, 85 queries, top-1 0.40)
   vs 0.975 at n=48; no-homologue pairs 0.890; label-shuffle ≈0.499.
   Shape (0.882) > chemistry (0.798) for exact ligand; combined best.
   The round-3 number was flattered by a small, duplication-heavy set.
5. **Designs:** 96 ligand-on vs 96 context-off designed sequences for 24
   pockets saved as FASTA; mean interface recovery 60.1% vs 42.6%
   (proxy only — not validated binders).

## Is it large data now? (explicit, with numbers)

**For this measurement, yes; as a corpus, no.**

- 200 complexes = **4.2×** round 3 (48); 48,907 residues (4.8×);
  2,123 interface residues (3.6× the 587); **141 distinct ligand codes**
  (vs 25); 152 new complexes are pairwise sequence-deduplicated (no
  pair among them has 3-mer Jaccard > 0.30 — see below).
- That is enough that the paired effect is known to **±2.2 pp** and the
  chemistry increment to ±1.2 pp. More complexes would narrow CIs
  slowly (√n) without changing the conclusion.
- But 200 is **0.17%** of the 118,927 PDB entries matching even our
  restrictive filters (X-ray, ≤2.5 Å, 1 protein entity, ≥1 nonpolymer,
  all years; RCSB count 2026-12-19), and 136 is 0.59% of the 23,097
  matching entries released since 2023. It is not "all proteins", not
  all ligand complexes, and only 4 sampled designs per protein per
  condition. Training a model from scratch on this would still be
  small-data; measuring a paired effect with it is adequately powered.

## Dataset construction

Three strata, one protocol (chain A only, 60–400 residues, largest
non-solvent/non-ion HETATM group ≥8 heavy atoms and ≥5 carbons within
5 Å of a chain-A Cα, interface ≥4 residues with **Cα <5 Å** from any
ligand atom; incomplete-backbone residues dropped):

| Stratum | n | Residues | Interface res. | Distinct ligands | Provenance |
|---|---|---|---|---|---|
| `round3_48` | 48 | 10,178 | 587 | 25 | Round-3 set, stats reused read-only |
| `rcsb_2023plus` | 136 | 34,633 | 1,374 | 115 | Systematic RCSB sample (below) |
| `round3_pool` | 16 | 4,096 | 162 | 16 | Round-3 pool passers not selected then |
| **Total** | **200** | **48,907** | **2,123** | **141** | analysed: 48,886 res., 2,122 interface |

- **RCSB systematic sample:** Search API query X-ray, resolution ≤2.5 Å,
  exactly 1 protein polymer entity, ≥1 nonpolymer entity, initial
  release ≥2023-01-01 → **23,097 entries** (median resolution of selected
  1.81 Å, range 1.05–2.5; releases 2023:49, 2024:39, 2025:23, 2026:25).
  All IDs shuffled (seed 37); first **600** candidates fetched:
  212 passed filters; failures — 168 no PDB-format file (mmCIF-only,
  verified 404 for `.pdb` / 200 for `.cif`: a real selection bias),
  91 chain-A length outside 60–400, 97 no qualifying ligand,
  29 interface <4, 3 oversized. Source: RCSB PDB (wwPDB archive data,
  CC0); LigandMPNN MIT.
- **Deduplication:** greedy sequence dedup — a candidate was skipped if
  its chain-A sequence 3-mer Jaccard vs any already-kept protein
  (including the round-3 48) exceeded 0.50. **121 near-duplicates were
  skipped** (e.g. same-target drug-discovery series at Jaccard
  0.88–1.00). Result: among the 152 new complexes there is **no pair
  with Jaccard > 0.30**; all 23 high-Jaccard pairs in the full set are
  inside the legacy round-3 48. Ligand duplication capped by
  round-robin selection over ligand codes (cap 8 per code among new;
  actual max 3) — selection therefore favours ligand diversity over
  repeated cofactors, the opposite bias to round 3.
- The round-3-pool stratum shrank from a 40 target to 16 because most
  of its 54 passers were near-duplicates of already-kept proteins;
  the shortfall was topped up from the RCSB pool (hence 136 not 112).
- Full per-complex manifest: `dataset_manifest.csv` (PDB, ligand, atoms,
  residues, interface, stratum, resolution, release date) in the round-4
  L2 directory; audit in `results/prep_audit.json`.

## Conditions and controls

Identical to round 3: LigandMPNN `ligandmpnn_v_32_020_25`, seed 37,
T=0.1, **4 designs/protein/condition**, three conditions — `ligand`
(atom context on), `noligand` (atom context off, same weights: the clean
ablation), `shuffled` (ligand coordinates permuted among ligand atoms,
seed 37: same point cloud, wrong element per site). New complexes run in
waves of 32 with identical chunking across conditions (paired exact),
per-complex resumable cache; **152/152 new paired-complete**, plus 48
reused = **200/200 analysed, none incomplete**. The round-3 subset
reproduced its published numbers exactly in this pipeline
(65.5 / 49.0 / 62.0%, paired +17.0 pp), validating the analysis code.
Interface = Cα <5 Å; core/surface/mid strata as round 3 (mutually
exclusive, interface excluded).

## Results

Pooled recovery (all 200):

| Condition | Overall (48,886) | Interface (2,122) | Non-interface | Core | Surface |
|---|---|---|---|---|---|
| Ligand | 50.1% | **62.6%** | 49.6% | 62.0% | 36.8% |
| No ligand | 48.8% | **47.2%** | 48.8% | 61.0% | 36.2% |
| Shuffled | 49.7% | **58.6%** | 49.3% | 61.7% | 36.7% |

Paired per-protein interface differences (protein bootstrap, 10,000):

| Contrast | All 200 | New 152 | RCSB 2023+ 136 | Round-3 48 | No-homolog 172* |
|---|---|---|---|---|---|
| Ligand − noligand | **+15.3 [+13.2,+17.5], 164/200** | +14.8 [+12.4,+17.3], 123/152 | +14.6 [+12.0,+17.4], 111/136 | +17.0 [+12.7,+21.4], 41/48 | +14.5 [+12.2,+16.8], 139/172 |
| Shuffled − noligand | +11.3 [+9.4,+13.3], 152/200 | +10.6 [+8.4,+12.9] | +10.5 [+8.3,+13.0] | +13.3 | — |
| Ligand − shuffled | **+4.0 [+2.9,+5.2], 123/200** | +4.1 [+2.8,+5.6], 89/152 | +4.1 [+2.7,+5.6], 79/136 | +3.7 [+1.7,+5.7] | +3.9 [+2.6,+5.2] |

\*No-homolog = proteins whose max sequence 3-mer Jaccard to any other
selected protein ≤0.30 (drops 28, all from the legacy set's families).

- **Localisation holds at scale:** non-interface paired gain is only
  +0.9 pp [+0.7,+1.2]; overall +1.6 pp. The ligand effect is at the
  interface, as it should be.
- **Why smaller than round 3 (+15.3 vs +17.0)?** The new set is
  drug-like-ligand-rich and deduplicated rather than cofactor- and
  family-heavy; noligand interface baseline fell slightly (47.2 vs
  49.0%) and ligand-on fell more (62.6 vs 65.5%). The 2023+ stratum
  (+14.6) vs legacy (+17.0) gap is consistent with some pretraining
  memorisation inflating the classic set, though CIs overlap.
- Extremes: largest gains 8QFI/FMN +71.9 pp, 8PY7/ACV +68.8, 3ERT/OHT
  +62.5; worst 9VLV/EH9 −25.0 pp (4 interface residues), 8CH8/ULC and
  7GSU/I8M −12.5. 16/200 negative — small interfaces dominate the tail.
- **Calibration (continuity with L2.3):** interface ECE now slightly
  *better* with ligand (0.039 vs 0.050 noligand, 0.037 shuffled;
  8,488 design-positions/condition), Brier 0.484 vs 0.650, native NLL
  1.228 vs 1.749. At n=48 ECE was unchanged (0.047 vs 0.045); at n=200
  a small ECE improvement resolves. Surface remains worst-calibrated
  (ECE 0.058 ligand, overconfident).

## Pocket retrieval at scale

Same hand-built descriptors as round 3 (pocket = any heavy atom <5 Å;
descriptors from pocket residues only, no ligand atoms/size): shape
15-d, chemistry 28-d, combined block-normalised; cosine; label-shuffle
control 1,000 permutations; homologue exclusion drops pairs with
sequence 3-mer Jaccard >0.30 (23 pairs, all legacy).

Exact ligand code (200 pockets, 19,900 pairs, 130 positive, 85 queries):

| Descriptor | AUROC | Top-1 | Hit@5 | P@5 | AUROC no-homolog |
|---|---|---|---|---|---|
| Shape | 0.882 | 0.29 | 0.51 | 0.19 | 0.869 |
| Chemistry (z) | 0.798 | 0.32 | 0.45 | 0.17 | 0.770 |
| Chemistry (raw) | 0.851 | 0.35 | 0.48 | 0.19 | 0.830 |
| **Combined** | **0.903** | **0.40** | **0.56** | **0.24** | **0.890** |
| Sequence Jaccard | 0.682 | 0.32 | 0.40 | 0.13 | 0.637 |
| Label shuffle | ≈0.499 (95% range ≈[0.45,0.56]) | — | — | — | — |

Ligand class (392 positive pairs, 91 queries): combined AUROC 0.780
(top-1 0.59), chem_raw 0.776, shape 0.734, chemistry-z 0.734, sequence
0.607; no-homolog combined 0.768. New-only exact-ligand combined AUROC
0.878 (31 positive pairs — repeats are rare by design in the diverse
set, so this subset is noisy).

Interpretation: combining shape+chemistry still wins, shape still beats
chemistry for exact ligand, and chemistry catches up for ligand class —
the round-3 qualitative ordering survives. But absolute performance is
far below the n=48 numbers (combined 0.975 → 0.903, top-1 0.78 → 0.40
against 199 candidates instead of 47). Deduplication removed the
same-family easy positives. Pocket location is still leaked by defining
the pocket from the bound ligand; blind pocket detection will score
lower again.

## Designed sequences (protein creation, proxy-evaluated)

24 new pockets (distinct ligands, mostly 2023+ stratum), the same 4
sampled designs per condition extracted to
`designs/designed_sequences.fasta` (96 ligand-on + 96 context-off +
24 native references; per-design interface/overall recovery in headers;
`designs/design_summary.json`):

| Condition | Mean interface recovery | Mean overall recovery | Best interface |
|---|---|---|---|
| Ligand-on designs | 60.1% | 51.0% | 90.9% |
| Context-off designs | 42.6% | 49.5% | 80.0% |

These are *new sequences* for real pockets, and ligand conditioning
makes their interface residues much more native-like. They are **not**
validated binders: no folding, stability, affinity, or expression
measurement; native recovery is a designability proxy, and non-native
residues can bind while native-like ones can fail.

## Limitations

- **Pretraining leakage:** LigandMPNN trained on PDB. Legacy strata
  (64 complexes, mostly pre-2015) were very likely in training; the
  2023+ stratum post-dates training but homologues of those proteins
  may not. Absolute recovery is optimistic everywhere; the paired
  condition difference on identical backbones is the claim.
- **Selection biases:** X-ray only, ≤2.5 Å (2023+ stratum), single
  protein entity, chain A 60–400 residues, PDB-format availability
  (168/600 sampled excluded as mmCIF-only), one ligand copy, partner
  chains removed (oligomer interfaces incomplete in all conditions).
- **4 designs** at T=0.1: per-protein interface recovery is coarse;
  pooled/paired statistics carry the claim. 20/200 paired differences
  are exactly zero, mostly small interfaces.
- Bootstrap CIs treat proteins as independent; the new set is
  deduplicated at Jaccard ≤0.30 pairwise, but distant homologues and
  shared folds remain, so CIs are still slightly narrow.
- Recovery ≠ binding. Retrieval pocket defined from bound ligand.
  Similar pocket ≠ similar function.

## Files

All under `~/workspace/protein-inverse-folding-lab/layers/round4/L2_binding/`
unless noted: `L2_MEGA.md` (mega file), `dataset_manifest.csv`,
`scripts/{prep,run_mpnn,analyze,retrieval,metadata,designs}.py`,
`inputs/manifest_{new,all}.json` + cleaned/shuffled PDBs,
`outputs/{ligand,noligand,shuffled}/stats/` (152 new × 3),
`results/{summary,retrieval,prep_audit,metadata}.json`,
`results/residues.csv`, `designs/{designed_sequences.fasta,design_summary.json}`,
logs in `results/*.log`. Connector spec:
`~/workspace/protein-inverse-folding-lab/layers/round4/connectors/connector_L2_binding.md`
+ `.schema.json`. Round-3 inputs/stats reused read-only; streamlit_app
untouched.

## Explain-back questions for Apon

1. The paired effect shrank from +17.0 pp (48 complexes) to +15.3 pp
   (200), and the 2023+ stratum gives +14.6 pp. Why is the smaller
   number the stronger claim, and what are two different reasons
   (dataset composition vs pretraining leakage) the legacy set might
   read higher?
2. Retrieval combined AUROC fell from 0.975 to 0.903 when we scaled and
   deduplicated, yet shape > chemistry for exact ligand survived.
   What was the n=48 set letting the descriptor "cheat" on, and why
   does top-1 fall much faster than AUROC as the candidate pool grows?
3. Ligand-on designs recover 60.1% of interface residues vs 42.6%
   context-off. State exactly what this does and does not prove about
   those 96 designed sequences binding their ligands — and name the
   next measurement (computational or wet-lab) that would most cheaply
   falsify a design.
