# Forecast tomorrow’s bike rentals

A Capital Bikeshare operations planner has just received today’s final rental count. **How many rides should the team expect across the system tomorrow?** Build a Python program that answers that question, then replay three months of history to see how much trust the answer deserves.

On the final 92 days of 2012, a four-input model missed by **916 rentals per day on average**. The simpler rule “use yesterday’s count” missed by **952**. The modest gain and the days that went badly are both part of the portfolio story.

![Recorded and predicted daily rentals from October 22 to November 4, 2012. On October 29 the forecast remained above 6,000 while recorded rentals fell to 22.](figures/october-forecast.png)

### What you’ll build

One command evaluates historical forecasts and saves each prediction for inspection. Another reads the latest daily totals and prints the next day’s estimate. This is **supervised learning** because historical examples include the answer, and **regression** because that answer is a number. The planner could use it to flag unusually busy days for staffing review. Choosing which stations to restock would require station-level data.

Follow the guide in order on your first pass. The code, daily counts and timing checks are included. [Download the illustrated PDF guide](bike-rental-forecast.pdf).

## 1. Run your first forecast

Download the repository or clone it, then open a terminal in the folder containing `forecast.py`. Use Python 3.10, the version used for the results here. A virtual environment gives the project its own installed packages. On macOS or Linux, run these lines in order.

```bash
python3 -m venv .venv
source .venv/bin/activate
python forecast.py predict
```

On Windows PowerShell, use `py -3.10 -m venv .venv` for the first line and `.\.venv\Scripts\Activate.ps1` for the second. Installation needs internet access. After setup, the included data lets you work offline.

**Expected output** with the supplied history is `2013-01-01 forecast: 2,373 rentals`. The file ends on December 31, 2012. Here, “tomorrow” always means the day after the last observed date.

### What each tool does

| Tool | Why it earns its place | Where you use it |
| --- | --- | --- |
| Python | A small script can be run by you or a scheduled job. | Run the commands and follow the functions in `forecast.py`. |
| pandas | Dates and past observations have to line up exactly. | Read a CSV, check for missing dates and build one row per forecast. |
| scikit-learn | It provides a tested regression model, preprocessing and scoring. | Fit a scaler and a Ridge model together, then measure prediction error. |
| CSV | You can inspect inputs and mistakes in a spreadsheet. | Open `data/daily_rentals.csv` and the generated `outputs/` files. |
| unittest | Timing bugs can make a forecast look better than it is. | Run `python -m unittest -v` to check two timing assumptions. |

**First checkpoint.** Open the data file. Read the last two rows. Which date should the program print? A correct date is a basic check you can perform before judging the number.

## 2. Build one training example by hand

Each line in the input CSV gives a date and the total rides recorded across the system that day. There are 731 consecutive days from January 2011 through December 2012. A **target** is the number we want to predict. A **feature** is a piece of information we can use at the moment we make the forecast.

Imagine it is the end of Friday, January 7, 2011. The seven recorded totals, oldest first, are **985, 801, 1,349, 1,562, 1,600, 1,606 and 1,510**. Cover the next line of the CSV. You now know everything the model gets to see for Saturday.

| Input for Saturday, January 8 | Value | How you know it on Friday night |
| --- | ---: | --- |
| Yesterday’s rentals | 1,510 | Friday has finished. |
| Same day last week | 985 | The previous Saturday is seven days back. |
| Average over the previous seven days | 1,344.7 | Add the seven counts and divide by seven. |
| Weekend indicator | 1 | The calendar identifies Saturday. A weekday gets 0. |

Now uncover January 8. Its **959 rentals** are the target. Repeating this exercise down the file creates a training table. The first seven dates supply history, leaving 724 dates with complete features and a known target.

### Follow the timing in the code

In `features()`, `history.shift(1)` aligns Friday’s count with Saturday’s row. `history.shift(7)` aligns the previous Saturday. Taking `.rolling(7).mean()` **after the one-day shift** keeps Saturday out of its own average.

This ordering prevents **data leakage**, which occurs when an input reveals information unavailable at prediction time. The original source includes same-day casual and registered rides. Adding them gives the target exactly. It also includes observed weather, which would only be known after the day unfolded. The project keeps the date and total count from the source.

**Check your understanding.** Work out the four inputs for Sunday, January 9. Then compare with the CSV. Yesterday should now be 959 and the same day last week should be 801. The seven-day window has dropped January 1 and gained January 8.

## 3. Fit the model and measure its error

Start with two **baselines**, simple rules that set a score to beat. One copies yesterday’s count. The other copies the same weekday last week. On January 8 the first rule predicts 1,510. Its absolute error is |1,510 − 959| = **551 rides**. Average that distance across all forecast days to get **mean absolute error (MAE)**. Lower is better, and a planner can interpret the units directly.

The model learns a weight for each of the four inputs. It multiplies each standardized input by its weight, adds the results and includes a starting value called an intercept. During **training**, Ridge regression chooses weights that reduce squared prediction errors while penalizing very large weights. This is helpful when several inputs describe the same recent demand. `StandardScaler` puts counts and the weekend flag on comparable scales. `train_model()` fits the scaler and model together on training rows.

| Stage | Dates scored | What the program can learn from |
| --- | --- | --- |
| Initial fit | None | Complete examples from Jan 8, 2011 through Jun 30, 2012 |
| Validation | Jul 1–Sep 30, 2012 | The initial fit, held fixed throughout these 92 days |
| Final test | Oct 1–Dec 31, 2012 | A fresh fit using all complete examples through Sep 30 |

```bash
python forecast.py evaluate
python forecast.py evaluate --period test
```

**Validation** is the period to use for experiments. Reserve the **test** period for checking your chosen design. A random split would let later days influence a model used to predict earlier ones. Within each evaluation window, the weights stay fixed. Each evening, the latest observed count becomes available for the next forecast. This simulates 92 successive one-day forecasts.

| Forecast rule | Validation MAE | Final test MAE |
| --- | ---: | ---: |
| Copy yesterday | 728.4 | 951.7 |
| Copy the same day last week | 802.0 | 1,457.6 |
| Ridge regression | **683.2** | **915.6** |

Ridge cut test MAE by about **36 rides per day (3.8%)** relative to the stronger baseline. These figures describe forecast accuracy in this historical window. Measuring staffing savings would also require staffing decisions and their costs.

## 4. Investigate a miss and use the forecast

Open `outputs/test.csv` in a spreadsheet and sort `ridge_abs_error` from largest to smallest. On **October 29, 2012**, the model predicted **6,134** rides and the system recorded **22**. Yesterday had 4,459 rides and the previous Monday had 7,058. All three methods overestimated demand. The count alone cannot tell you whether weather, service availability or a recording issue explains the drop.

**Act on the evidence.** Look up the service log for that date if one is available. If operations had advance notice of a closure, an input recording the planned closure could help. For a fair experiment, you would need a timestamp showing when each notice was available. Adding an explanation discovered after the event would recreate the timing problem from step 2.

### Rehearse a daily handoff

1. After the day closes, append its date and final total to a copy of the input CSV. Keep one row per calendar day. The reader checks for gaps, duplicates and invalid counts.
2. Run `python forecast.py predict --data my_daily_rentals.csv` with that copy. The script refits on the entire supplied history and uses the same feature function as evaluation. Refitting on every invocation keeps this small demo self-contained. A team refreshing weights less often could save a fitted model and record its training cutoff.
3. Record the forecast date, estimate and last observed date. The next evening, pair the estimate with the actual count. Track the recent MAE beside the yesterday baseline so you can spot a loss of accuracy.

### Make the portfolio evidence your own

**Experiment.** Suppose demand follows a two-week rhythm. Add a `two_week_mean` column in `features()` using `yesterday.rolling(14).mean()`. Run validation again. The longer window removes seven early training examples. For a like-for-like comparison, fit the original and expanded versions on the same training dates. Update the first-complete-row test to match the new window and keep the future-data check passing.

**Report.** In your GitHub write-up, record your hypothesis, the dates, both validation scores and your decision to keep or drop the feature. Retain a daily example where it helped or hurt. This guide already discloses the historical test result. Fresh later observations would give your revised design an independent final check.

### Data and further reading

Hadi Fanaee-T (2013), *Bike Sharing*, UCI Machine Learning Repository. The included CSV retains all rows from `day.csv` and selects and renames `dteday` and `cnt` to `date` and `rentals`. The data is distributed under CC BY 4.0. [Dataset and original files](https://doi.org/10.24432/C5W894) · [Data license](https://creativecommons.org/licenses/by/4.0/).

For a second worked example of building forecasts from past observations, see the [scikit-learn lagged-features tutorial](https://scikit-learn.org/stable/auto_examples/applications/plot_time_series_lagged_features.html).
