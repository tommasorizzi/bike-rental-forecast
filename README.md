# Next-day bike rental forecasting

How many rides should Capital Bikeshare expect tomorrow? This Python command-line tool takes the final rental count for each day, fits a Ridge regression model and forecasts total rides across the system for the following day. It also lets you replay historical forecasts and inspect each day's error.

On the final 92 days of 2012, the model's mean absolute error was **915.6 rides per day**, a **3.8% reduction** over the stronger of two simple baselines: repeating yesterday's count. The project includes the data, the evaluation code and two tests that check which observations were available at prediction time.

[Original step-by-step README](README-original.md) · [Illustrated project guide (PDF)](bike-rental-forecast.pdf) · [Training mathematics (PDF)](bike-rental-training-math.pdf)

## Run a forecast

Use Python 3.10 to reproduce the example. Clone the repository and enter its directory.

```bash
git clone https://github.com/tommasorizzi/bike-rental-forecast.git
cd bike-rental-forecast
```

Create and activate a virtual environment using the commands for your platform.

| Platform | Create | Activate |
| --- | --- | --- |
| macOS / Linux | `python3.10 -m venv .venv` | `source .venv/bin/activate` |
| Windows PowerShell | `py -3.10 -m venv .venv` | `.\.venv\Scripts\Activate.ps1` |

Install the dependencies and run the tool with the included history.

```bash
python -m pip install -r requirements.txt
python forecast.py predict
```

```text
2013-01-01 forecast: 2,373 rentals
```

The example history ends on December 31, 2012. The date in the output is always one calendar day after the last date in the input. Each call to `predict` refits on the supplied history and prints a nonnegative, whole-number estimate.

### Use your own daily counts

Save a CSV with the header `date,rentals`. Provide one row per completed calendar day, with dates in `YYYY-MM-DD` format and nonnegative integer counts. The tool checks for gaps and duplicate dates. Eight consecutive days yield one complete training example, so use a longer history to learn variation across days and weeks.

```bash
python forecast.py predict --data my_daily_rentals.csv
```

For daily use, append the latest **observed** count after the day closes and rerun the command. Keep the forecast separately so you can compare it with the actual total the following evening. The bundled CSV shows the expected format. [Example input](data/daily_rentals.csv)

## How the model learns

Let $y_t$ be the number of rides on the day we want to predict. At the end of day $t-1$, we can construct four inputs from past counts and the calendar.

| Feature | Value for day $t$ | What it captures |
| --- | --- | --- |
| Yesterday | $y_{t-1}$ | The latest observed demand |
| Same day last week | $y_{t-7}$ | A weekly pattern |
| Seven-day average | $(y_{t-1}+\cdots+y_{t-7})/7$ | Recent demand smoothed over a week |
| Weekend | 1 on Saturday or Sunday, 0 otherwise | A known calendar effect |

For example, the first seven days in the dataset total 9,413 rides. The inputs for Saturday, January 8, 2011 are therefore **(1,510, 985, 1,344.7, 1)**. Its recorded 959 rides supply the target for that row. In the code, shifting the series by one day *before* taking the rolling average keeps that target out of its own inputs.

For each feature, scikit-learn's `StandardScaler` subtracts its training mean and divides by its training standard deviation. Let $z_i$ be the resulting four values for training row $i$. Ridge learns an intercept $b$ and four weights $w$ by minimizing

$$
\sum_{i=1}^{n} \left(y_i - (b + w^\top z_i)\right)^2
+ \alpha \sum_{j=1}^{4} w_j^2, \qquad \alpha = 1.
$$

The first term measures the total squared prediction error. The second penalizes large weights, which is useful when yesterday's count and the weekly average carry overlapping information. To predict, the model multiplies each standardized feature by its weight, adds the four contributions and then adds the intercept. The math guide works through an actual forecast using the fitted weights. [Worked calculation (PDF)](bike-rental-training-math.pdf)

## Reproduce the evaluation

```bash
python forecast.py evaluate
python forecast.py evaluate --period test
python -m unittest -v
```

The first command fits on 540 complete examples through June 30, 2012 and scores July through September. The second refits on 632 examples through September 30 and scores October through December. Within each 92-day window, the fitted weights and scales stay fixed. Each evening's observed count becomes available for the next morning's forecast date.

| Forecast method | Validation MAE · Jul–Sep | Test MAE · Oct–Dec |
| --- | ---: | ---: |
| Repeat yesterday | 728.4 | 951.7 |
| Repeat the same weekday last week | 802.0 | 1,457.6 |
| Ridge regression | **683.2** | **915.6** |

Mean absolute error (MAE) is the average distance between the estimate and the observed count, measured here in rides per day. Lower is better. The commands write one row per forecast date to `outputs/validation.csv` and `outputs/test.csv`. The two unit tests check the first training row by hand and verify that changing future observations cannot alter earlier forecasts.

### Inspect the largest miss

Sort `outputs/test.csv` by `ridge_abs_error` in descending order. On October 29 the forecast was **6,134 rides** and the recorded total was **22**. Yesterday's count was 4,459, so even the stronger baseline missed the abrupt drop. The historical counts show when demand diverged. Establishing why would require other evidence, such as a service log.

![Recorded and forecast daily rentals from October 22 to November 4, 2012. Recorded demand drops to 22 on October 29 while the forecast exceeds 6,000.](figures/october-forecast.png)

## Data

Hadi Fanaee-T (2013), *Bike Sharing*, UCI Machine Learning Repository. The included CSV preserves all 731 daily rows from 2011–2012 and selects two columns from `day.csv`, renaming `dteday` to `date` and `cnt` to `rentals`. The dataset is licensed under Creative Commons Attribution 4.0. [Original dataset](https://doi.org/10.24432/C5W894) · [Data license](https://creativecommons.org/licenses/by/4.0/)
