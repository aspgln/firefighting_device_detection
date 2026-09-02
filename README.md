# Firefighting Device Symbol Detection — Submission

**Start from the report:** [`Report_SSL.md`](Report_SSL.md) — the current version,
extended with the label-free (self-supervised) naming pipeline. The earlier
classifier-based version is preserved as [`Report_final.html`](Report_final.html) /
[`Report_final.pdf`](Report_final.pdf).

> **Note:** if HTML does not render correctly on your machine, the reports can be
> read directly on GitHub, which renders all figures. The full repository lives at
> https://github.com/aspgln/firefighting_device_detection

**Notebooks** (already executed — all outputs and figures are visible without running
anything), one per stage:

1. `a_prepare_datasets.ipynb` — dataset inspection + open-set split + crop dataset
2. `b_detector_train_and_evaluate.ipynb` — Stage 1: class-agnostic symbol detector
3. `c_classifier_and_clustering.ipynb` — Stage 2a: supervised crop classifier · original open-set rejection + clustering
4. `c2_embedding_comparison.ipynb` — **Stage 2b–3 (SSL revision):** the three embeddings
   (supervised YOLO26n-cls / SimCLR ResNet-18 / SimCLR DINOv2) loaded from their
   checkpoints and compared end to end — kNN naming, distance rejection criterion,
   clustering of the unseen pool
5. `d_test_evaluation.ipynb` — original pipeline on the untouched test split
6. `d2_test_evaluation.ipynb` — **SSL pipeline on the test split** (re-presents the
   guarded one-shot run and cross-checks against its stored results)

**SSL training and evaluation** live in [`ssl_eval/`](ssl_eval/) (see
`ssl_eval/SSL_EVAL_LOG.md` for the experiment log):

- `00`–`03` — crop set from the frozen detector; embedding caches; SimCLR training
  of the ResNet-18 rows (E2/E3) and the DINOv2 row (E6)
- `10`–`11` — encoder comparison (recall@1, pairwise separation, few-shot naming,
  rejection, clustering) and the frozen deployment config (`ssl_eval/config/final.json`)
- `12_test_final.ipynb` — the one-shot test (guarded: refuses to re-run while
  `ssl_eval/test_results/` exists)

Everything needed to re-run is included (datasets, trained weights in `models/` and
`ssl_eval/checkpoints/`, `helper.py`, `ssl_eval/src/`):
`pip install -r requirements.txt`, then run the notebooks in order. Training cells
skip automatically while the weights exist; delete the weights to retrain from
scratch. The DINOv2 backbone downloads once via torch hub.
