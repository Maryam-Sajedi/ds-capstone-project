# Development

How to set up the project, get the data, run the code, and contribute changes. New to the tools
(uv, ruff, pytest, nbdime)? See [TOOLS.md](TOOLS.md). For detailed uv help, see
[UV_SETUP.md](UV_SETUP.md).

## Setup

You need [uv](https://docs.astral.sh/uv/). It installs Python 3.13 and every package.

```bash
git clone git@github.com:Maryam-Sajedi/ds-capstone-project.git
cd ds-capstone-project
uv sync --all-groups
```

Check it works:

```bash
uv run python -c "import tensorflow, sklearn; print('ok')"
```

Open notebooks in VS Code and pick the `.venv` kernel (Python 3.13).

## Get the data

Data is not stored in Git. Put downloads into `data/raw/`.

**SECOM** (1.9 MB, public):

```bash
mkdir -p data/raw
curl -L -o data/raw/secom.zip https://archive.ics.uci.edu/static/public/179/secom.zip
unzip -o data/raw/secom.zip -d data/raw
```

This gives `secom.data`, `secom_labels.data` and `secom.names`.

**WM-811K** (2.1 GB, needs a free Kaggle account):

1. Sign in at [kaggle.com](https://www.kaggle.com).
2. Open the [WM-811K dataset page](https://www.kaggle.com/datasets/qingyi/wm811k-wafer-map) and click **Download**.
3. Unzip it into `data/raw/wm811k/`.

## Run

| Short version | Full version | What it does |
|---|---|---|
| `make setup` | `uv sync --all-groups` | Install or update the packages |
| `make train` | `uv run python -m src.train` | Train the model and save it to `models/` |
| `make predict` | `uv run python -m src.predict` | Use the saved model to predict |
| `make test` | `uv run pytest` | Run the tests |
| `make lint` | `uv run ruff check .` | Point out mistakes and messy code |
| `make format` | `uv run ruff format .` | Tidy up the code formatting |
| `make clean` | | Delete temporary files |

`make help` lists them. Until the SECOM pipeline replaces it, `make train` runs the template's
example model.

## Code layout

| Path | Purpose |
|---|---|
| `src/config.py` | All paths and settings: data folders, target column, random seed |
| `src/data.py` | Load the data and split it into train and test sets |
| `src/features.py` | Cleaning and feature engineering, shared by training and prediction |
| `src/train.py` | Train, evaluate and save the model |
| `src/predict.py` | Load a saved model and predict on new data |
| `tests/` | One test file per module in `src/` |
| `notebooks/` | Numbered notebooks, one per analysis step (`01_…`, `02_…`) |

Explore in notebooks. As soon as a piece of code is used twice, move it into `src/` and import it.
Cleaning steps belong in `src/features.py`, so training and prediction apply exactly the same
transformations.

## Workflow

- Work on a branch per step, never directly on `main`.
- Before committing: `make format`, `make lint`, and `make test` if `src/` changed.
- Commit `pyproject.toml` and `uv.lock` together when packages change (`uv add <package>`).
- Push the branch, open a pull request with `gh pr create --fill`, review the diff, merge.
- Notebook merge conflicts: see [TOOLS.md](TOOLS.md#nbdime-for-notebook-merge-conflicts).

## Troubleshooting

- Setup and package problems: [UV_SETUP.md](UV_SETUP.md#7-troubleshooting)
- After moving the project folder, rebuild the environment: delete `.venv/`, then run
  `uv sync --all-groups`.
- `ModuleNotFoundError: No module named 'src'` in a notebook: run the setup cell at the top.
