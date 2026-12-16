# Semiconductor Yield Intelligence

**Catching failing production runs early and recognising wafer defect patterns automatically,
using machine learning on real semiconductor manufacturing data.**

Data science capstone project · Python, scikit-learn, TensorFlow · Status: in progress (exploration done, modelling next)

---

## The problem

A modern chip fab logs hundreds of sensor readings for every production run, yet most quality
problems surface only at the end of the line, in a test that says *pass* or *fail*. By then the
material, machine time and energy are spent. On top of that, engineers inspect wafer maps (where
on the wafer the bad chips sit) by eye to guess the root cause, which is slow and inconsistent.

Two questions follow:

1. **Process data:** can we tell from the sensor data which runs are likely to fail, and which
   sensors drive the failures?
2. **Wafer maps:** can a model recognise the defect pattern on a wafer automatically, so that
   engineers can trace it to its cause faster?

## Goal

Build two models that answer those questions, and present them as one yield-intelligence story:

| Module | Data | Model | Output |
|---|---|---|---|
| **1. Run failure prediction** | SECOM sensor data | Imbalanced pass/fail classifier (scikit-learn) | Fail probability per run, ranked sensor groups, drift alerts |
| **2. Wafer defect classification** | WM-811K wafer maps | Convolutional neural network (TensorFlow) | Defect pattern per wafer, with a visual explanation |

The two datasets come from different fabs and are not linked, so the modules are built and
evaluated separately.

## Value proposition

**For** process and yield engineers in high-volume manufacturing,
**who** need to find quality problems before they become scrap,
**this project** turns raw sensor logs and wafer maps into early warnings and readable diagnoses.

- **Earlier detection:** a fail probability per run flags risky runs before final test, when
  intervention is still cheap.
- **Focused root-cause work:** instead of 590 sensors, engineers get a short list of sensor
  groups that consistently separate passing from failing runs, with a physical interpretation.
- **Process monitoring:** control charts show when the process drifts, so the model and the
  engineers know when the past stops describing the present.
- **Faster wafer triage:** automatic defect-pattern labels (such as Edge-Ring, Center, Scratch)
  replace manual inspection, and each pattern points to a family of likely causes, for example
  edge effects in deposition or etch, uniformity problems, or handling damage.

## MVP (minimum viable product)

The smallest version that delivers the value above. Details and success criteria:
[docs/project_plan.md](docs/project_plan.md).

1. **SECOM classifier** that beats the "always pass" baseline on precision-recall AUC and MCC,
   validated with nested cross-validation and on later runs than it was trained on, with
   confidence intervals.
2. **Sensor report:** the sensor groups the model relies on, checked for stability across folds.
3. **Wafer-map CNN** with per-class recall and a confusion matrix across the defect patterns.
4. **One command per model** (`make train`, `make predict`) that reproduces the results from the
   raw data.

Beyond the MVP: drift dashboard, Grad-CAM heat maps on misclassified wafers, and clustering of
unlabelled wafers into new pattern families.

## Data

| Dataset | What it contains | Source | License |
|---|---|---|---|
| **SECOM** | 1,567 production runs, 590 anonymised sensor readings each, a pass/fail label and a timestamp (July–October 2008) | [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/179/secom) | CC BY 4.0 |
| **WM-811K** | About 811,000 wafer maps from real production, around 170,000 of them labelled with one of 8 defect patterns or "none" | [Kaggle](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map), originally published by MIR Lab, National Tsing Hua University | CC0 |

The data is not stored in this repository. [docs/development.md](docs/development.md#get-the-data)
explains how to download it.

## Results so far

### Exploration of SECOM · [notebook](notebooks/01_secom_eda.ipynb)

**Failures are rare.** 104 of 1,567 runs fail (6.6%). A model that always predicts "pass" scores
93% accuracy while catching no failures, so this project is measured with precision-recall AUC
and MCC instead of accuracy.

**The process changed during the recording period.** The weekly fail rate drops from 10–23% in
July and August to 1–4% from September onwards.

![Weekly production volume and fail rate](images/01_weekly_fail_rate.png)

**The strongest single sensor may partly track time.** Sensor 59 separates passing from failing
runs best (AUC 0.69), but its level also falls steadily over the quarter, like the fail rate. Two
other sensors (247, 519) step down around 24 August, which points to a process change. This is
why the model will also be tested on later runs than it was trained on.

![Top sensors over time, failed runs in red](images/01_top_sensors_over_time.png)

**Fewer real signals than columns.** 122 of the 590 sensors are constant or nearly constant. The
remaining 468 collapse into 281 groups of near-duplicate sensors (correlation above 0.95).

**Missing values carry information.** For 8 sensors, runs where the value is missing fail about
half as often (4.5% vs 8.8%). The model therefore gets "was missing" indicators instead of only
filled-in values.

**The signal is weak and spread out.** Only 21 sensors differ significantly between passing and
failing runs after correcting for multiple testing. The model has to combine many weak signals.

### Modelling

| Step | Status |
|---|---|
| SECOM pass/fail classifier | Next |
| SECOM drift monitoring | Planned |
| WM-811K exploration | Planned |
| WM-811K defect CNN | Planned |

Results will be added here as each step is finished.

## Repository structure

```
├── notebooks/
│   ├── 01_secom_eda.ipynb      SECOM exploration (done)
│   └── EDA-and-modeling.ipynb  modelling notebook (next step)
├── src/                        reusable code: config, data loading, features, training, prediction
├── tests/                      tests for the code in src/
├── images/                     figures used in this README and the presentation
├── data/                       raw and processed data (not in Git)
├── models/                     trained models (not in Git)
└── docs/
    ├── project_plan.md         goal, value proposition, MVP, success criteria, risks
    ├── development.md          setup, commands and workflow
    ├── guide.md                step-by-step walkthrough of the analysis
    ├── TOOLS.md                plain-language explanation of the tools
    └── UV_SETUP.md             detailed uv reference
```

`src/` still contains the capstone template's example pipeline. The SECOM pipeline replaces it in
the modelling step.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/). Python 3.13 and all packages are installed by uv.

```bash
git clone git@github.com:Maryam-Sajedi/ds-capstone-project.git
cd ds-capstone-project
uv sync --all-groups
```

Then download the data ([how](docs/development.md#get-the-data)) and open
`notebooks/01_secom_eda.ipynb` in VS Code with the `.venv` kernel. All commands are listed in
[docs/development.md](docs/development.md).

## Tech stack

Python 3.13 · pandas · scikit-learn · SciPy · TensorFlow · matplotlib, seaborn · uv · ruff · pytest

## Author

Maryam Sajedi · Data science capstone, neuefische · [GitHub](https://github.com/Maryam-Sajedi)

Built on the [neuefische data science capstone template](https://github.com/neuefische/ds-capstone). Released under the [MIT License](LICENSE).
