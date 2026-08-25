# Firefighting Device Symbol Detection — Submission

**Start from the report:** [`Report_final.html`](Report_final.html) (download and open
in a browser — fully self-contained), or [`Report_final.pdf`](Report_final.pdf).

> **Note:** if the HTML does not render correctly on your machine, the same report can
> be read directly on GitHub — open
> [`Report_final.md`](https://github.com/aspgln/firefighting_device_detection/blob/main/Report_final.md),
> which GitHub renders with all figures. The full repository lives at
> https://github.com/aspgln/firefighting_device_detection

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
