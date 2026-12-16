# Project plan

The why and the what of the project: who it is for, what it must deliver, how success is
measured, and what could go wrong. The [README](../README.md) gives the short version.

## 1. Problem statement

Semiconductor fabs record hundreds of sensor readings per production run, but a run's quality is
known only after a downstream test. Failed runs waste material, machine time and energy, and
their cause is hard to find among hundreds of correlated, partly missing signals. Separately,
engineers classify the spatial pattern of defects on wafer maps by eye to narrow down root
causes, which is slow and inconsistent between people.

## 2. Users and their needs

| User | Need | What this project gives them |
|---|---|---|
| Process engineer | Know which runs are at risk and which process steps to look at | Fail probability per run; short list of sensor groups linked to failures |
| Yield engineer | Classify defect patterns quickly and consistently | Automatic pattern label per wafer, with a heat map showing what the model looked at |
| Quality / production manager | See whether the process is stable over time | Control charts and drift indicators |

## 3. Value proposition

Turn raw sensor logs and wafer maps into **early warnings** and **readable diagnoses**, so that
quality problems are found earlier and traced to their cause faster.

- **Earlier detection** of failing runs, before final test.
- **Focus:** from 590 sensors to a handful of sensor groups worth investigating.
- **Monitoring:** knowing when the process has drifted and the model needs retraining.
- **Consistent wafer triage** instead of manual, person-dependent labelling.

## 4. Scope

**In scope**

- Module 1, SECOM: pass/fail classification, sensor importance and its stability, drift analysis.
- Module 2, WM-811K: defect-pattern classification with a CNN and an explainability view.
- Reproducible code: one command to train, one to predict.

**Out of scope**

- Linking the two datasets: they come from different fabs and share no identifiers.
- Real-time deployment in a fab, or integration with manufacturing systems.
- Physical root-cause confirmation: sensor names in SECOM are anonymised, so interpretations stay
  hypotheses.

## 5. MVP

The smallest version that shows the value proposition works.

| # | Deliverable | Done when |
|---|---|---|
| 1 | SECOM pass/fail classifier | Precision-recall AUC and MCC beat the "always pass" baseline, with 95% confidence intervals, under nested cross-validation and on a time-ordered hold-out set |
| 2 | Sensor report | The top sensor groups are listed with how often each was selected across folds |
| 3 | Wafer-map CNN | Per-class recall and a confusion matrix are reported on a held-out test set for all defect classes |
| 4 | Reproducible pipeline | `make train` and `make predict` run from the raw data and recreate the reported numbers |

**Stretch goals** (after the MVP)

- Drift dashboard with control charts on the key SECOM sensors.
- Grad-CAM heat maps on misclassified wafers.
- Autoencoder embeddings to group unlabelled wafers into new pattern families.

## 6. Success criteria and metrics

Accuracy is not used as a headline metric: with 6.6% failures, a model that always says "pass"
reaches 93%.

| Module | Primary metric | Supporting metrics | Baseline to beat |
|---|---|---|---|
| SECOM | Precision-recall AUC | MCC, recall of failing runs at a fixed false-alarm rate, 95% confidence intervals | PR-AUC = 0.066 (the fail rate, what a random model gets) |
| WM-811K | Macro-averaged recall (each class counts equally) | Per-class recall and precision, confusion matrix | Majority class and a simple non-CNN model |

## 7. Data

| Dataset | Size | Key issues found or expected |
|---|---|---|
| SECOM ([UCI](https://archive.ics.uci.edu/dataset/179/secom)) | 1,567 runs × 590 sensors | 6.6% failures; 4.5% missing values, partly informative; 122 constant or near-constant sensors; strong redundancy; process change in late August 2008 |
| WM-811K ([Kaggle](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map)) | ~811,000 maps, ~170,000 labelled | Strong class imbalance; label noise; maps come in different sizes and must be resized |

## 8. Approach

**Module 1, SECOM**

1. Exploration: imbalance, missing data, redundancy, time effects. *(done)*
2. Pipeline: drop constant sensors, impute with missing-value indicators, scale, select
   features, classify. Every step that learns from data sits inside the cross-validation loop.
3. Models: start with logistic regression, then tree-based models; handle imbalance with class
   weights.
4. Validation: nested cross-validation for model choice, plus a time-ordered hold-out set,
   because the process changes over time.
5. Drift: control charts and rolling statistics on the key sensors.

**Module 2, WM-811K**

1. Exploration: class counts, map sizes, examples per class.
2. Preprocessing: resize to one size (method documented), train/validation/test split by class.
3. CNN with class weights and geometry-preserving augmentation (rotations and flips, which do not
   change the defect pattern).
4. Evaluation: per-class recall, confusion matrix, Grad-CAM on errors.

## 9. Risks

| Risk | Impact | Mitigation |
|---|---|---|
| SECOM is small and noisy | Unstable scores | Confidence intervals; nested cross-validation; report stability, not one number |
| Time drift in SECOM | A random split overstates performance | Time-ordered hold-out set |
| Data leakage | Over-optimistic results | All learned preprocessing inside the pipeline |
| WM-811K size (2.1 GB) | Slow training on a laptop | Work on the labelled subset; small images; prototype on a sample |
| Label noise in WM-811K | Lower ceiling for accuracy | Inspect misclassified examples; report per-class results |
| Anonymised SECOM sensors | Physical interpretation is limited | Present interpretations as hypotheses for engineers to check |

## 10. Roadmap

| Step | Content | Status |
|---|---|---|
| 1 | Setup: environment, data download | Done |
| 2 | SECOM exploration | Done |
| 3 | SECOM classifier | Next |
| 4 | SECOM drift monitoring | Planned |
| 5 | WM-811K exploration | Planned |
| 6 | Wafer-map CNN | Planned |
| 7 | Optional: clustering unlabelled wafers | Stretch |
| 8 | Final write-up and presentation | Planned |
