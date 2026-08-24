# End-to-end pipeline — final numbers (script d, run 260824)

## Frozen pipeline (models/pipeline_config.yaml, written by c)
detector  detector_singleclass_yolo26m.pt  (YOLO26m, single class, trained/evaluated in b)
          at confidence 0.25
crop      context rule: grow 0.5 per side, minimum 16 px pad
classifier classifier_crops_yolo26n.pt  (yolo26n-cls, 35 seen classes,
          trained/evaluated in c)
rejection tau = 0.9734  (calibrated: keeps 97.5% of correct seen-validation crops)
clustering classifier penultimate features -> PCA 20 -> HDBSCAN (min size 5)

## Validation (model selection happened here; numbers read from c's CSVs)
classifier seen accuracy 0.9972; unknown-recall 1.000;
cluster purity 1.000

## Test (untouched, 18 drawings, 424 boxes)
stage 1  recall 417/424 = 0.983, precision 0.921, 36 false positives
stage 2  seen: {'correct': 389, 'called_unknown': 15}
         end-to-end correct = 389/411 seen ground-truth boxes = 0.946
         unseen: {'called_unknown': 13}
stage 3  46 unknowns -> 3 clusters + 3 noise (contingency in stage3_cluster_contingency.csv)

All figures: report/figures/part1_dataset ... part5_test/
