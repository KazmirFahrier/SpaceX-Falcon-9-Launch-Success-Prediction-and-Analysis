# Model card

## Intended use

This study asks how well the recorded Falcon 9 landing label can be predicted from information
available before launch. It is an educational retrospective analysis, not an operational SpaceX
system.

## What is predicted

The course label is 1 when the booster came down under control and 0 for everything else. Of the
30 zeros among 90 launches, 19 boosters never tried to land,
2 were lost before landing, and 9 tried and failed.
The label therefore mixes "not meant to land" with "failed to land".

| Class | OutcomeGroup | Outcome | Launches |
| --- | --- | --- | --- |
| 1 | Landed | True ASDS | 41 |
| 1 | Landed | True RTLS | 14 |
| 1 | Landed | True Ocean | 5 |
| 0 | No landing attempt | None None | 19 |
| 0 | Tried and failed | False ASDS | 6 |
| 0 | Lost before landing | None ASDS | 2 |
| 0 | Tried and failed | False Ocean | 2 |
| 0 | Tried and failed | False RTLS | 1 |

## Evaluation design

All results use five expanding windows. The first model trains on flights 1 through 40 and tests
on 41 through 50. The training history then expands by ten flights until the final test window,
flights 81 through 90. Preprocessing is fitted independently inside every training window.

`BalancedAccuracy` and `ROCAUC` pool all 50 test predictions. The columns that end in `Mean`
average the four windows that contain both outcomes. The pooled ROC AUC also compares launches
from different windows, which is why the historical rate baseline does not get 0.5 there although
it gives every launch in a window the same probability.

## Results

| Model | BalancedAccuracy | BalancedAccuracyCILow | BalancedAccuracyCIHigh | BalancedAccuracyMean | ROCAUC | ROCAUCMean | Brier | LogLoss | F1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Legs or grid fins rule | 0.727 | 0.577 | 0.889 | 0.750 | 0.725 | 0.750 | 0.110 | 0.372 | 0.929 |
| Random forest | 0.689 | 0.537 | 0.852 | 0.699 | 0.636 | 0.690 | 0.157 | 0.500 | 0.889 |
| Logistic regression | 0.669 | 0.531 | 0.821 | 0.708 | 0.576 | 0.643 | 0.150 | 0.601 | 0.905 |
| Gradient boosting | 0.521 | 0.375 | 0.691 | 0.524 | 0.566 | 0.619 | 0.234 | 0.687 | 0.779 |
| Historical rate baseline | 0.500 | 0.500 | 0.500 | 0.500 | 0.640 | 0.500 | 0.207 | 0.606 | 0.876 |
| Time only logistic | 0.500 | 0.500 | 0.500 | 0.500 | 0.394 | 0.537 | 0.186 | 0.592 | 0.876 |

The best learned model is **Random forest** with balanced accuracy
**0.689** [0.537, 0.852], against
**0.500** for the historical rate. The rule "it lands if it has legs
or grid fins" scores **0.727** [0.577, 0.889] without any other input. The
test windows hold only 11 zeros, so one more correct zero is worth 0.045. The gaps between
the rule, the random forest and logistic regression are about that size, and the order of the two
learned models flips when windows are averaged instead of pooled. This study does not name a
winner.

## What the models catch

| Model | FailedLandingsFlagged | FailedLandings | NoAttemptFlagged | NoAttempt | LandingsDoubted | Landings |
| --- | --- | --- | --- | --- | --- | --- |
| Historical rate baseline | 0 | 3 | 0 | 8 | 0 | 39 |
| Time only logistic | 0 | 3 | 0 | 8 | 0 | 39 |
| Legs or grid fins rule | 0 | 3 | 5 | 8 | 0 | 39 |
| Logistic regression | 0 | 3 | 4 | 8 | 1 | 39 |
| Random forest | 0 | 3 | 5 | 8 | 3 | 39 |
| Gradient boosting | 0 | 3 | 3 | 8 | 9 | 39 |
| Calibrated logistic | 2 | 3 | 1 | 8 | 4 | 39 |
| Logistic without class weights | 0 | 3 | 4 | 8 | 0 | 39 |

The models find some boosters that were not meant to land. None of the compared models flags a
landing that then failed. The calibrated logistic model does flag two, but only because it puts
seven of the ten launches in window 71 to 80 just below 50%, and four of those landed.

Repeating the backtest on attempted landings only, with the same windows, gives:

| Model | EvaluationSamples | Failures | FailuresCaught | LandingsDoubted | BalancedAccuracy |
| --- | --- | --- | --- | --- | --- |
| Historical rate baseline | 42 | 3 | 0 | 0 | 0.500 |
| Logistic regression | 42 | 3 | 0 | 3 | 0.462 |
| Random forest | 42 | 3 | 0 | 5 | 0.436 |

## Input groups

| FeatureSet | BalancedAccuracy | BalancedAccuracyMean | Brier |
| --- | --- | --- | --- |
| Legs and grid fins only | 0.714 | 0.732 | 0.144 |
| All explicit inputs | 0.669 | 0.708 | 0.150 |
| All historical features | 0.669 | 0.708 | 0.154 |
| Mission and booster | 0.656 | 0.693 | 0.163 |
| Mission only | 0.593 | 0.581 | 0.241 |
| Time only | 0.500 | 0.500 | 0.186 |
| Explicit without legs and grid fins | 0.474 | 0.500 | 0.210 |

Almost all of the signal comes from legs and grid fins. The time only model predicts a landing
for every test launch, so its 0.500 does not show that the era is unimportant. `ReusedCount` is
not used, because the source recorded it after the last launch and it gives away the outcome.

## Shuffled folds against time order

| Model | Training | ScoredOn | BalancedAccuracy | Lowest | Highest | Runs |
| --- | --- | --- | --- | --- | --- | --- |
| Logistic regression | Shuffled | All launches | 0.773 | 0.725 | 0.800 | 40 |
| Logistic regression | Shuffled | Test window launches | 0.698 | 0.663 | 0.727 | 40 |
| Logistic regression | Time order | Test window launches | 0.669 | 0.669 | 0.669 | 1 |
| Random forest | Shuffled | All launches | 0.796 | 0.750 | 0.833 | 10 |
| Random forest | Shuffled | Test window launches | 0.714 | 0.702 | 0.727 | 10 |
| Random forest | Time order | Test window launches | 0.689 | 0.689 | 0.689 | 1 |

Shuffled folds look better mostly because they also score the early launches, which are easier.
Scored on the same 50 launches, the remaining gap is small compared with the intervals above.

## Calibration

Sigmoid calibration changed the Brier score from **0.150** to
**0.178** (worse) and the log loss from
**0.601** to **0.574**
(better). The application keeps the uncalibrated model.

That model uses balanced class weights, which shift its probabilities. Without them the same model
scores **0.682** balanced accuracy and a Brier score of
**0.142**. The difference is small and was seen only after testing.

## Important limitations

1. The dataset contains only 90 launches and ends in November 2020.
2. The label mixes boosters that were not meant to land with landings that failed.
3. The landing rate rises over time, so the training and test launches differ.
4. The final ten launches are all landings, so balanced accuracy and ROC AUC are not defined in
   that window.
5. Launch site, booster hardware, and period are confounded. No coefficient or importance is a
   cause.
6. The bootstrap intervals resample the 50 test predictions. They do not refit the models, and
   they treat launches of the same booster as independent.

More about the data is in `docs/DATA_NOTES.md`.

## Reproduction

Run `python scripts/generate_report.py` after installing the project with `requirements.lock`.
Generated CSV files and interactive figures are written beneath `reports/`.
