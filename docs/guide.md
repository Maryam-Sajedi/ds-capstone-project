# Project guide

A step-by-step guide you can keep open next to your notebooks. Each part says what to do, why, and what you should see.

---

## Part A · Step 2 explained: what the SECOM exploration does and how

**Exploratory data analysis (EDA)** is the step before modelling. You don't build a model yet. You learn what the data looks like, find problems, and make decisions you will need later. The notebook is `notebooks/01_secom_eda.ipynb`. Each numbered section below matches a section in it.

### 1. Load and align the data

**Why:** SECOM comes as two files. `secom.data` holds the 590 sensor values per run. `secom_labels.data` holds the pass/fail label and the time of each run. Row 1 in one file belongs to row 1 in the other.

**How:**
- `pd.read_csv(..., sep=" ", header=None)`: the files use spaces, not commas, and have no header row.
- Columns are renamed `s000` to `s589` so they are easier to read than `0` to `589`.
- The label is changed from `-1`/`1` to `0` = pass, `1` = fail. scikit-learn treats `1` as the "positive" class, which here is the failure we want to catch.
- `pd.to_datetime(..., format="%d/%m/%Y %H:%M:%S")`: the dates are day first. Without the format, pandas would read `01/08/2008` as 8 January instead of 1 August.
- `pd.concat([...], axis=1)` puts the label, the time and the sensors side by side in one table, `df`.

**Check:** `df.shape` should be `(1567, 592)`: 590 sensors + `timestamp` + `fail`.

### 2. Class balance

**Why:** If almost every run passes, a model can look good while being useless.

**How:** `df["fail"].value_counts()` counts passes and fails.

**Result:** 1,463 pass, 104 fail (6.6%). Always guessing "pass" gives 93.4% accuracy and catches no failures. That is why we will use **PR-AUC** and **MCC** instead of accuracy.

### 3. Fail rate over time

**Why:** If the process changed during the recording period, a model trained on mixed time periods can learn "when" instead of "why".

**How:** `df.set_index("timestamp").resample("W")` groups runs by week. For each week we count runs and failures, then divide.

**Result:** 10–23% of runs fail per week in July and August, but only 1–4% from September. Something in the process changed.

### 4. Missing data

**Why:** Models can't handle empty values, so we must decide how to fill them. First we need to know where they are.

**How:**
- `df[sensors].isna().mean()`: the share of missing values per sensor (per column).
- `.mean(axis=1)`: the same per run (per row).
- **Fisher's exact test:** for sensors with at least 5% missing, does the fail rate differ when the value is missing vs present?

**Result:** 4.5% of all values are missing. 28 sensors are more than half empty. For 8 sensors, "missing" goes with fewer failures, so missingness itself is information. In step 3 we will add a "was missing" column instead of only filling the gap.

### 5. Sensors with no information

**Why:** A sensor that always shows the same value can't tell pass from fail. It only adds noise and computation.

**How:** `df[sensors].nunique()` counts the distinct values per sensor. One or zero means constant. We also flag sensors where a single value covers 99% of runs.

**Result:** 116 constant + 6 near-constant sensors. 468 are left. Dropping them is safe because we didn't look at the label to decide.

### 6. Redundancy between sensors

**Why:** Two sensors measuring almost the same thing make "which sensor matters?" unstable. The model may pick one twin in one run and the other twin in the next.

**How:**
- `df[informative].corr().abs()`: the correlation between every pair of sensors.
- `np.triu(...)` keeps each pair once (the upper triangle of the matrix).
- **Hierarchical clustering** (`linkage`, `fcluster`) groups sensors whose correlation is above 0.95.

**Result:** 143 pairs are almost identical (r > 0.99). The 468 sensors form only 281 groups.

### 7. Which sensors differ between pass and fail?

**Why:** A first idea of where the signal is.

**How:**
- **Mann-Whitney U test** per sensor: compares the values on failing runs with the values on passing runs. It doesn't assume a normal distribution, which suits messy sensor data.
- **AUC as effect size:** the chance that a random failing run has a higher value than a random passing run. 0.5 means no difference.
- **Benjamini-Hochberg correction:** with 464 tests, about 23 would look "significant" at p < 0.05 by pure chance. The correction adjusts for that.

**Result:** 21 sensors stay significant, and the best has AUC 0.69. So the signal is weak and spread over many sensors.

**Important:** we don't use this ranking to choose model features. Doing that on all the data before splitting would leak test information into training, a classic beginner mistake.

### 8. Sensor behaviour over time

**How:** the top 3 sensors plotted in time order, with a rolling mean (the average of the last 50 runs) and failed runs in red.

**Result:** `s059` drifts downwards over the whole period, just as the fail rate does. Its "signal" may partly be time. `s247` and `s519` drop in steps around 24 August, which looks like a process change.

### 9. Save

`df.to_parquet(...)` saves the clean, time-sorted table. Parquet is faster than CSV and keeps the data types (dates stay dates). No filling of gaps, no scaling: those go inside the model pipeline in step 3.

### Your task for step 2

Open the notebook and write the **Findings** cell at the bottom in your own words, 5 bullets. If you can explain each one without looking, you understand step 2.

---

## Part B · Working with the project in VS Code

VS Code and its Python and Jupyter extensions are already installed on your Mac.

### Open the project

1. Open VS Code → **File → Open Folder…** → choose `Materials/ds-capstone-project` → **Open**.
   Or in Terminal, inside the project folder: `code .`
2. If VS Code asks "Do you trust the authors?", choose **Yes**.
3. The project's files appear in the left sidebar (Explorer).

### Choose the right Python (kernel)

This step matters: the notebook must use the project's own environment (`.venv`), which has TensorFlow and the other libraries.

1. Open `notebooks/01_secom_eda.ipynb`.
2. Click **Select Kernel** at the top right of the notebook.
3. Choose **Python Environments… → .venv (Python 3.13)**.
4. Check: the top right should now show `.venv (Python 3.13)`.

If `.venv` isn't in the list: open **Terminal → New Terminal** in VS Code, run `uv sync --all-groups`, then try again.

### Run code

| Action | How |
|---|---|
| Run one cell | Click inside it, press `Shift + Enter` |
| Run all cells | **Run All** button at the top |
| Restart, start clean | **Restart** button at the top, then **Run All** |
| New code cell | Hover between two cells → **+ Code** |
| New text cell | Hover between two cells → **+ Markdown** |

Always restart and **Run All** before you trust a result. Running cells out of order can leave old variables behind.

### Look at the data

- **Variables panel:** click **Variables** at the top of the notebook. It lists every variable (`df`, `X`, `weekly`…) with its type and size.
- **Data Viewer:** in the Variables panel, click the table icon next to `df`. It opens as a spreadsheet you can sort and filter. Try sorting by `s059`.
- **In code:** add a new cell and try these one at a time:

```python
df.head()  # first 5 rows
df.shape  # (rows, columns)
df["fail"].value_counts()  # passes vs fails
df[["s059", "s247"]].describe()  # mean, min, max, quartiles
df.isna().sum().sort_values(ascending=False).head(10)  # most-missing sensors
```

- **Charts:** they appear under the cell. The saved copies are in `images/` and you can click them in the Explorer.

### Practice exercise

In a new cell, plot sensor `s103` over time the same way as section 8. Change the column name in the code from section 8 and run it. Does `s103` drift like `s059`?

---

## Part C · Working with GitHub in this repository

The project lives in `Maryam-Sajedi/ds-capstone-project`, made from the neuefische capstone
template. [development.md](development.md#workflow) sets the working rules, and you follow them even when working alone:

- **Never work directly on `main`.** Do each piece of work on a branch, then open a pull request
  (PR) to merge it into `main`.
- **Commit `pyproject.toml` and `uv.lock` together** whenever packages change.
- **Run `make format` and `make lint`** before you commit, and **`make test`** if you changed `src/`.
- **Explore in notebooks; move reusable code into `src/`.**

Run the commands below yourself in VS Code's terminal (**Terminal → New Terminal**). It opens
inside the project folder.

### 1. Fix your git name (one time)

Your global git name is `“Maryam`, with a stray quote mark at the start. Fix it:

```bash
git config --global user.name "Maryam Sajedi"
```

Check: `git config --global user.name` should print `Maryam Sajedi`.

### 2. Check which branch you are on

```bash
git branch --show-current
```

It should say `secom-eda`. That branch already holds the move into the template (the SECOM
notebook, this guide, the new packages). To make a new branch for the next step:

```bash
git switch -c secom-model
```

### 3. See what will be committed

```bash
git status
```

You should see files like `README.md`, `pyproject.toml`, `uv.lock`, `src/config.py`,
`notebooks/01_secom_eda.ipynb` and `docs/guide.md`. You should **not** see `data/`, `models/`,
`images/` or `.venv/`. The template's `.gitignore` keeps those out of Git because:

- `data/`: the datasets have their own licences and download links, and WM-811K is 2 GB.
  GitHub rejects files over 100 MB.
- `models/` and `images/`: they can be recreated by running the code.
- `.venv/`: anyone can rebuild it with `uv sync --all-groups`.

### 4. Tidy, check, commit

```bash
make format
```

```bash
make lint
```

```bash
make test
```

```bash
git add .
```

```bash
git commit -m "Add SECOM exploration notebook and project setup"
```

### 5. Push the branch and open a pull request

```bash
git push -u origin secom-eda
```

```bash
gh pr create --fill
```

`--fill` uses your commit message as the PR title. The command prints a link to the PR. Open it,
read through the changes on the **Files changed** tab, then click **Merge pull request**.

Afterwards, update your local `main`:

```bash
git switch main
```

```bash
git pull
```

### 6. Your routine from now on

For each step of the roadmap:

1. `git switch main` and `git pull`.
2. `git switch -c <short-step-name>`.
3. Work, committing small pieces with clear messages.
4. `make format`, `make lint`, `make test`.
5. `git push -u origin <short-step-name>`, then `gh pr create --fill`, review, merge.

**VS Code alternative:** the **Source Control** icon in the left sidebar does the same with
buttons: write a message → **Commit** → **Publish Branch** / **Sync Changes**.

**About the GitHub Actions:** the template has workflows (`.github/workflows/`) that add issues
and PRs to the neuefische project board. They need secrets that only the neuefische
organisation has, so on your personal copy they may show a red ✗ on your PR. That does not
block merging and does not mean your code is broken.
