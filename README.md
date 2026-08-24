# Firefighting Device Symbol Detection — Submission

**Start from the report:** [`Report.html`](Report.html) (download and open in a browser —
fully self-contained).

Everything here is also available on GitHub in case you run into any compatibility
issues: https://github.com/aspgln/firefighting_device_detection

**Notebooks** (already executed — all outputs and figures are visible without running
anything), one per stage:

1. `a_prepare_datasets.ipynb` — dataset inspection + open-set split + crop dataset
2. `b_detector_train_and_evaluate.ipynb` — Stage 1: class-agnostic symbol detector
3. `c_classifier_and_clustering.ipynb` — Stage 2: crop classifier · Stage 3: open-set rejection + clustering
4. `d_test_evaluation.ipynb` — final pipeline on the untouched test split

Everything needed to re-run is included (datasets, trained weights in `models/`,
`helper.py`): `pip install -r requirements.txt`, then run the notebooks in order.
Training cells skip automatically while the weights exist in `models/`; delete the
weights to retrain from scratch.
