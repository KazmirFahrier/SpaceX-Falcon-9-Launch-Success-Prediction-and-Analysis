# Falcon 9 Landing Success: Temporal Generalization and Probabilistic Modeling

This project rebuilds a standard random split landing prediction exercise as a reproducible
temporal forecasting study. It asks:

> How well can Falcon 9 first stage landing success be predicted from information available before
> launch, and how does model performance change as the program matures?

The most important result is not a headline accuracy score. The label counts every launch without a
controlled landing as unsuccessful, and 19 of those 30 boosters never tried to land. One rule about
landing hardware predicts this label as well as any model tested here, and none of the compared
models flags a landing that then failed.

## Key result

Five expanding windows evaluate every model on launches that occur after its training data.

| Model | Balanced accuracy | 95% bootstrap interval | Average of windows | ROC AUC | Brier | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Legs or grid fins rule | 0.727 | [0.577, 0.889] | 0.750 | 0.725 | 0.110 | 0.929 |
| Random forest | 0.689 | [0.537, 0.852] | 0.699 | 0.636 | 0.157 | 0.889 |
| Logistic regression | 0.669 | [0.531, 0.821] | 0.708 | 0.576 | 0.150 | 0.905 |
| Gradient boosting | 0.521 | [0.375, 0.691] | 0.524 | 0.566 | 0.234 | 0.779 |
| Historical rate baseline | 0.500 | [0.500, 0.500] | 0.500 | 0.640 | 0.207 | 0.876 |
| Time only logistic | 0.500 | [0.500, 0.500] | 0.500 | 0.394 | 0.186 | 0.876 |

The rule says that a booster lands if it carries legs or grid fins. It needs no other input.

The test windows hold only 11 unsuccessful launches, so one more correct call among them is worth
0.045. The first three rows are too close to rank, and random forest and logistic regression change
places when windows are averaged instead of pooled. Logistic regression is used for interactive
inference because it is interpretable and has the best Brier score of the learned models.

## What the label counts

| Group | Launches | Course label |
| --- | ---: | ---: |
| Landed | 60 | 1 |
| No landing attempt | 19 | 0 |
| Tried and failed | 9 | 0 |
| Lost before landing | 2 | 0 |

The test windows contain 8 launches without a landing attempt and 3 failed landings. The rule and
random forest flag 5 of the 8 and logistic regression flags 4. None of them flags any of the 3.
Trained and tested on attempted landings only, no model does better than guessing.

The complete generated result is in [reports/model_card.md](reports/model_card.md), and
[docs/DATA_NOTES.md](docs/DATA_NOTES.md) explains the columns.

![Dashboard overview](docs/dashboard-overview.png)

## Evaluation design

```text
Train flights 1 to 40   Test flights 41 to 50
Train flights 1 to 50   Test flights 51 to 60
Train flights 1 to 60   Test flights 61 to 70
Train flights 1 to 70   Test flights 71 to 80
Train flights 1 to 80   Test flights 81 to 90
```

Preprocessing is fitted separately inside each training window. Aggregate metrics use all 50 out
of period predictions. Fold variation and a percentile bootstrap interval show how unstable the
result is at this sample size. The bootstrap resamples the test predictions. It does not refit the
models, so the true uncertainty is larger.

The final test window contains ten landings and nothing else. ROC AUC and balanced accuracy are
therefore not identifiable for that fold alone, which is why the project reports both individual
windows and aggregate out of period performance.

Shuffled five fold validation gives higher scores, about 0.77 for logistic regression and 0.80 for
random forest. Most of that gap comes from which launches are scored. On the same 50 launches the
shuffled scores are 0.70 and 0.71, close to the time ordered 0.67 and 0.69. Time order is used
because it is the right test for a forecast, not because it changes the ranking.

## Experiments

The study deliberately limits model comparison to a few contrasting approaches:

1. Historical rate baseline
2. Time only logistic regression
3. Legs or grid fins rule
4. Logistic regression with explicit mission and booster inputs
5. Random forest
6. Gradient boosting

The feature ablation study compares seven input sets. Legs and grid fins alone reach 0.714, all
explicit inputs 0.669, and all explicit inputs without legs and grid fins 0.474, so these two
columns carry almost all of the signal. The time only model predicts a landing for every test
launch. Its 0.500 therefore does not show that the era is unimportant.

## Probability calibration and uncertainty

Every model is scored with accuracy, balanced accuracy, ROC AUC, Brier score, log loss, precision,
recall, and F1. The raw logistic model is compared with sigmoid calibration fitted through temporal
splits inside each training window.

Sigmoid calibration changed the Brier score from 0.150 to 0.178, which is worse, and the log loss
from 0.601 to 0.574, which is better. The raw logistic probability remains in the application,
accompanied by its backtest metrics and uncertainty interval.

The model uses balanced class weights. Without them it scores 0.682 and a Brier score of 0.142. That
difference is small and was seen only after testing, so the application was not changed to match it.

## Error analysis and interpretation

Generated diagnostics include:

1. Every incorrect out of period logistic prediction with mission context
2. Performance by expanding window
3. Calibration curves
4. Feature ablations
5. Logistic coefficient direction and magnitude
6. Permutation importance across all five test windows
7. Which kinds of unsuccessful launch each model flags

Permutation importance pools all 50 test predictions, because a single window holds at most three
unsuccessful launches. Coefficients and importance are descriptive, not causal, because historical
era, site, and booster configuration are confounded.

## Interactive dashboard

The Dash application has three views:

1. **Overview** presents the key finding, comparison table, what the label counts, and the explicit
   inference form.
2. **Historical Analysis** shows landing rates and outcomes by year, sites, payload, orbit, and
   reuse.
3. **Model Diagnostics** shows temporal windows, uncertainty, calibration, ablations, permutation
   importance, and prediction errors.

Every inference feature is visible: launch number, payload mass, booster flight count, orbit, launch
site, grid fins, and landing legs. The booster flight count includes the launch itself, and a count
above 1 means that the booster is reused. Impossible values are refused, and an estimate outside
the range of the data says so. The data ends in November 2020.

![Model diagnostics](docs/dashboard-diagnostics.png)

## Data and SQL architecture

```text
Verified IBM course dataset
        ↓
Schema validation and SHA 256 check
        ↓
DuckDB analytical queries
        ↓
Expanding window experiments
        ↓
Generated reports and Dash application
```

DuckDB supplies the annual, site, and modeling views. The source download is checked against a
pinned SHA 256 digest before it is cached locally, and the cached copy is checked each time it is
read.

## Run locally

Python 3.11 or newer is required.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -c requirements.lock -e ".[test]"
pytest
spacex-dashboard
```

Open `http://127.0.0.1:8051`. The dashboard shows the saved results in `reports/` when they match
the data and the code, and runs the experiments again otherwise. It accepts connections from this
computer only. Set `HOST=0.0.0.0` to open it to the network, and `PORT` to change the port.

`requirements.lock` holds exact package versions, and the tracked results were made with the set for
Python 3.12. The set for Python 3.11 gives the same key result table. Only the probabilities of
gradient boosting differ, from the fourth decimal of its Brier score.

The project needs scikit-learn 1.9 or newer, which Python 3.10 cannot install. Since that version
the random forest uses the class weights when it draws the rows for each tree. Versions 1.7 and 1.8
draw rows evenly and weight them afterwards. They give flight 64, a landing, 50.3% instead of
48.1%, so the forest scores 0.702 instead of 0.689. That is one launch, and the forest is still
below the rule.

To regenerate every tracked result and interactive report figure:

```bash
python scripts/generate_report.py
```

For a production WSGI server:

```bash
python -m pip install -c requirements.lock -e ".[deploy]"
gunicorn app:server
```

## Authored case study notebooks

1. `notebooks/01_exploratory_analysis.ipynb`
2. `notebooks/02_temporal_modeling.ipynb`
3. `notebooks/03_model_interpretation.ipynb`

These notebooks contain no assignment instructions, course banners, or hidden execution state.
They use the tested package as the single implementation source.

## Repository map

```text
app.py                          WSGI entry point
src/spacex_falcon/data.py       Retrieval, checksum, and validation
src/spacex_falcon/analytics.py  DuckDB analytical queries
src/spacex_falcon/features.py   Explicit feature specifications
src/spacex_falcon/outcomes.py   What each recorded landing outcome means
src/spacex_falcon/evaluation.py Backtesting, models, calibration, and uncertainty
src/spacex_falcon/saved.py      Saving and loading experiment results
src/spacex_falcon/model.py      Deployment model and inference record
src/spacex_falcon/dashboard.py  Three view analytical application
notebooks/                      Authored portfolio case study
reports/                        Generated model card, tables, errors, and figures
docs/DATA_NOTES.md              Label, columns, and source file
requirements.lock               Exact package versions
tests/                          Automated scientific and application tests
archive/ibm_coursework/         Original course artifacts retained for provenance
```

## Provenance and limitations

The processed launch data and archived exercises come from the IBM Skills Network Data Science
Capstone course. The new package, temporal experiments, authored notebooks, tests, reports, and
dashboard form the portfolio case study. See [docs/PROVENANCE.md](docs/PROVENANCE.md).

This is an educational retrospective analysis, not an operational SpaceX system. The repository
does not yet declare a software license because the owner must separately confirm the terms that
apply to the archived course material.
