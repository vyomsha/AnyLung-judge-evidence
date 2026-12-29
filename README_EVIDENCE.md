# AnyLung Seven-Step Evidence

Status: **complete**

Completed training jobs: 9/9. Seeds: [7, 42, 99].

NIH -> patient-separated splits -> baseline/generic/acquisition training -> validation-only thresholds
-> clean and severity evaluation -> repeated-seed statistics -> CheXpert external evaluation -> conclusion.

Main table: `tables/MASTER_RESULTS.csv`. Primary comparison: `tables/PRIMARY_COMPARISON.csv`.
Individual seeds: `tables/per_seed_metrics.csv`. Paired effects: `tables/paired_comparisons.csv`.
Frozen thresholds: `tables/thresholds_validation_only.csv` and `threshold_lock.json`.
Audits: `audits/`. Raw predictions: `predictions/`. Checkpoints and histories: `training/`.
Settings and data hashes: `protocol.json`. Logs: `run_log.jsonl`. Figures: `figures/`.
Code snapshot: `code/`. File hashes: `evidence_manifest.json`.

## Interpretation

The baseline includes the original horizontal flip. Generic and acquisition arms each apply one extra operation with probability 0.65.
Full NIH test and the selected 5,000-image CheXpert subset receive clean and moderate-condition evaluation.
Mild/moderate/severe curves use a fixed, random, label-independent subset of up to 2000 images per dataset.
Compare clean and corrupted scores within the same cohort. Moderate subset predictions are reused exactly from full-cohort predictions.
All three seeds contribute equally; uncertainty is not computed by pretending seed-repeated images are independent.
No CheXpert data participates in training, checkpoint selection or threshold selection in this runner.
CheXpert uncertainty and blanks are treated as negative, matching the existing project; the subset has selected prevalence.
Historical test results have already been examined. These are controlled retrospective reruns, not a newly untouched test set.
Synthetic degradations are acquisition-inspired proxies. They do not establish clinical readiness.
A confidence interval containing zero does not support a clear directional improvement. Report it even when unfavorable.

## Measured Primary Effects

- acquisition vs baseline: mean AUROC-drop reduction 0.0125; seed/patient 95% interval [0.0090, 0.0164].
- generic vs baseline: mean AUROC-drop reduction 0.0044; seed/patient 95% interval [0.0024, 0.0062].
- acquisition vs generic: mean AUROC-drop reduction 0.0081; seed/patient 95% interval [0.0056, 0.0118].
