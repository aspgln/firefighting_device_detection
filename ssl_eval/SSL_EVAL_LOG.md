# SSL / embedding evaluation log (SSL_EVAL_SPEC.md implementation)

## ▶ RESUME HERE
DONE end to end (260902): E6 won (columns A–D), config frozen, and the ONE-SHOT
test has been RUN — `test_results/` guard is in place, do not delete. Test result:
396/411 seen named (vs 389 original), 0 wrong names, 13/13 unseen flagged, 15/15
detector FPs absorbed; UNKNOWN pool → 10 clusters + 9 singletons, purity 0.977.
`Report_SSL.md` updated: Summary rewritten (user's structure), full encoder table +
rejection-criterion math in §3, E1/E3/E6 test ablation in §4.2, HDBSCAN-vs-HAC
test comparison + 2D figure in §4.3, Appendices E (kNN errors) and F (SSL
implementation + training curves). Root notebooks `c2_embedding_comparison.ipynb`
(end-to-end 3-encoder validation comparison, cross-checked vs caches) and
`d2_test_evaluation.ipynb` (test re-presentation, cross-checked vs the stored
one-shot results) executed; README updated.
**Next action: Report_SSL §2 roadmap figure(s) (inference + training diagrams,
zero-/few-shot branches) — user is drawing these; then final proofread/export.**

## Pipeline map (run order)
| notebook | role | artifact |
|---|---|---|
| 00_setup_crops | frozen detector → mini-NMS → GT match → context crops | `crops/crop_index.csv` + PNGs |
| 01_embed_frozen_encoders | E1 (YOLO-cls), E4 (SimCLR-STL10), E5/E5m (DINOv2) | `embeddings/E*.npz` |
| 02_train_simclr_resnet18 | train E2 (scratch) + E3 (STL10 finetune) | `checkpoints/simclr_E{2,3}.pt`, npz |
| 03_train_simclr_dinov2 | train E6 (DINOv2, last 2 blocks, SimCLR) | `checkpoints/simclr_E6.pt`, npz |
| 10_eval_single_encoder | column A deep dive for ONE encoder (set `ENCODER_ID`; currently E6) | figures |
| 11_eval_all_encoders | columns A–D for all rows, pick + freeze | `config/final.json` |
| 12_test_final | guarded single test run — **not yet run** | `test_results/` |

## Experiment table (key numbers from 11_eval_all_encoders, val splits only)
| row | encoder | auroc_u (A) | B2 macro @k5 | C: AUROC / unseen-recall / named-wrong | D: ARI / effort | artifact |
|---|---|---|---|---|---|---|
| E1 | YOLO26n-cls penultimate (supervised) | 0.964 | 0.996 | 0.998 / 0.985 / 2 | 0.810 / 14 | embeddings/E1.npz |
| E2 | SimCLR scratch, 300 ep | 0.993 | 0.997 | 0.718 / 0.173 / 110 | 0.539 / 24 | checkpoints/simclr_E2.pt |
| E3 | SimCLR STL10-init full finetune, 100 ep | 0.902 | 0.992 | 0.906 / 0.526 / 63 | 0.877 / 21 | checkpoints/simclr_E3.pt |
| E4 | SimCLR STL10 frozen | 0.896 | 0.964 | 0.882 / 0.782 / 29 | 0.670 / 31 | embeddings/E4.npz |
| E5 | DINOv2 frozen (CLS) | 0.924 | 0.965 | 0.989 / 0.940 / 8 | 0.589 / 38 | embeddings/E5.npz |
| E5m | DINOv2 frozen (CLS⊕meanpatch) | 0.912 | 0.966 | 0.989 / 0.932 / 9 | 0.604 / 35 | embeddings/E5m.npz |
| **E6** | **DINOv2 last-2-blocks SimCLR ft, 30 ep** | **0.995** | **0.999** | **0.999 / 1.000 / 0** | 0.791 / 20 | checkpoints/simclr_E6.pt |

Frozen config (`config/final.json`): encoder E6, centering on, k=5,
reject τ = 0.813 (2.5th pct of correct val_seen 5-NN scores), HAC cut t = 0.32.

## 260902 — results & observations
- **LOO recall@1 on val_unseen saturates at 1.0 for every encoder** (near-duplicate
  crops of the same sheet family) — so pairwise AUROC became the effective column-A
  ranking signal; the diff-sheet variant also stays 0.99–1.0. The spec's headline
  measurement can't separate encoders on this data; the rejection column (C) is
  where they differ dramatically.
- **E6 wins across the board** and answers the spec's E6 question positively:
  line-art SimCLR adaptation *does* help the natural-image prior (E5→E6:
  auroc_u 0.924→0.995, C-AUROC 0.989→0.999, B3 unseen→seen leakage 22→2 crops).
- **E2 (scratch) looks great on column A but collapses on column C**
  (AUROC 0.718, unseen recall 17 %): it separates unseen classes locally but its
  train-gallery similarities don't calibrate — lowest loss (0.29), lowest effective
  rank (160), partial instance memorisation. Lesson: never pick an SSL encoder on
  in-pool metrics alone.
- **Distance rejection matches max-softmax on E1** (0.998 vs 0.999) but E6's
  distance gate beats both with 0 named-wrongly at threshold.
- **Column D**: labelled t = 0.32, label-free t = 0.52 (gap 0.20 — label-free route
  over-merges; documented, labelled route frozen). E6 rejected pool: 152 crops →
  11 clusters + 9 singletons, purity 1.0, ARI 0.791; every unseen class gets ≥1
  clean cluster; the 24V-power-cord over-rejections shatter into small clusters
  (they'd cost ~8 extra clicks). HDBSCAN baseline on the same pool: ARI 0.827 but
  7 crops dumped to noise. Zero-shot bound (no gate, all 841 val crops): purity
  0.993 but ARI 0.41 — the gate stays worth having.
- **Centering ablation**: helps DINOv2 rows a lot on pairwise AUROC (E5 no-centre
  0.796 → centred 0.924), tiny effect on E1/E2 — matches the spec's anisotropy
  expectation. Centering stays on.
- 260902 build note: fixed crop set rebuilt from the frozen detector
  (train 2512+86FP / val_seen 708+13FP / val_unseen 133 / test 424+15FP, GT counts
  cross-checked against the spec table; val_seen has 710 GT boxes on disk vs 709
  in the spec — off-by-one noted, not chased).

## 260902 — design decisions
- **New crop set** instead of reusing `crops/context_det`: that folder lacked
  val_unseen/test detector crops and its build script was lost. 00 rebuilds
  everything from the frozen detector with the report's corrected-matching rule
  (mini-NMS IoU 0.5, loose GT match IoU ≥ 0.1) and caches raw detections, so the
  whole crop set is reproducible from one notebook.
- **SSL pool = 2512 matched train crops** (no fp_pool, unlike the SSL/ round) —
  matches the spec's "2,515 train crops" definition; FP crops stay in the index
  (`matched=False`) for the test-time gate to handle.
- **Augmentations follow spec 1.1** (small affine ±15°, 1 px dilate/erode, mild
  noise, background-context paste; no flips/colour/blur) — replaces the SSL/
  round's Rot90 recipe. Temperature 0.07 per spec (SSL/ used 0.1).
- **E2 scratch trained 300 ep** (spec says ~100): the SSL/ round showed scratch
  needs longer; documented deviation.
- **E6 conservative**: last 2 blocks only (spec allows 2–4), head lr 3e-4,
  blocks lr 3e-5, 30 ep, batch 256 @ 224 px.
- **Hard-group "BC variants" assumed to be** fire-broadcasting-line + speaker
  (the two classes whose crops carry the "BC" letter code, merged by hand in
  report §3.4). Verify if that reading is wrong.
- **Column D "smallest t with purity ≈ 1"** implemented as: largest t on the
  over-splitting side of the purity cliff (purity ≥ 0.99 on val_seen) — the
  literal "smallest" would always return t≈0.
