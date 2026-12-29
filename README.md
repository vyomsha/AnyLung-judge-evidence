# AnyLung: experiment evidence

This repository contains code and supporting outputs for a retrospective study of acquisition-inspired robustness in chest X-ray classification.

## Where to start

`code/AnyLung_Seven_Step_Run.py` is the experiment runner. `code/degradations.py` contains degradation routines.

`README_EVIDENCE.md` summarizes the experiment. The protocol, runtime, threshold lock, and exact degradation settings are recorded in the root files.

Download and extract `AnyLung_results_and_supplement.zip` for the figures, tables, and supplement folders. The supplement contains post-hoc diagnostics and training curves; it did not retrain or recalibrate the models.

## Study and limits

Three matched arms were run with seeds 7, 42, and 99. Thresholds were selected on validation data. NIH test data and a selected 5,000-image CheXpert subset were evaluated.

The CheXpert subset is not the official test benchmark; its selection and label policy affect interpretation. Synthetic degradations approximate acquisition variation and do not establish clinical readiness. The matched three-epoch training budget does not establish convergence.

Patient images and raw prediction CSVs are not included. Re-running the experiment requires separately obtained datasets, compatible dependencies, and the paths and checkpoints used by the source; this package is not a turnkey reproduction. See the experiment and supplement documentation for configuration and limitations.

For judging, follow the fair's evidence-submission instructions.
## Source provenance
The opening module descriptions in `code/AnyLung_Seven_Step_Run.py` and the ZIP's `supplement/AnyLung_Overnight_Finish.py` were removed after the experiment. The current scripts are not byte-identical to the experiment-era versions, which remain in earlier Git history. Where evidence metadata identifies source hashes, compare them against the original versions rather than treating the edited files as exact hashed originals.
