"""One-day-ahead system-wide bike rental forecasts."""
import argparse
from pathlib import Path

import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA = Path(__file__).parent / "data" / "daily_rentals.csv"
WINDOWS = {
    "validation": ("2012-07-01", "2012-09-30"),
    "test": ("2012-10-01", "2012-12-31"),
}


def read_history(path):
    frame = pd.read_csv(path, usecols=["date", "rentals"])
    frame["date"] = pd.to_datetime(frame["date"], format="%Y-%m-%d", errors="raise")
    history = frame.set_index("date")["rentals"].sort_index()
    if history.empty or history.index.hasnans or not history.index.equals(
        pd.date_range(history.index.min(), history.index.max(), freq="D")
    ):
        raise ValueError("Provide one row per calendar day with no gaps or duplicate dates.")
    counts = pd.to_numeric(history, errors="raise")
    if counts.isna().any() or (counts < 0).any() or (counts % 1 != 0).any():
        raise ValueError("Rental totals must be nonnegative whole numbers.")
    return counts


def features(history):
    """Index each row by the day being predicted. Its count is still unknown."""
    yesterday = history.shift(1)
    return pd.DataFrame({
        "yesterday": yesterday,
        "last_week": history.shift(7),
        "week_mean": yesterday.rolling(7).mean(),
        "weekend": (history.index.dayofweek >= 5).astype(int),
    }, index=history.index)


def train_model(inputs, targets):
    model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    return model.fit(inputs, targets)


def evaluate(history, period):
    start, end = WINDOWS[period]
    inputs = features(history).dropna()
    train = inputs.loc[inputs.index < start]
    holdout = inputs.loc[start:end]
    if train.empty or len(holdout) != len(pd.date_range(start, end)):
        raise ValueError(f"Evaluation requires training history and every day of {period}.")
    model = train_model(train, history.loc[train.index])
    predictions = pd.DataFrame({
        "actual": history.loc[holdout.index],
        "yesterday": holdout["yesterday"],
        "last_week": holdout["last_week"],
        "ridge": model.predict(holdout).clip(min=0),
    }, index=holdout.index)
    predictions["ridge_abs_error"] = (predictions["actual"] - predictions["ridge"]).abs()
    return predictions


def forecast_next(history):
    inputs = features(history).dropna()
    if inputs.empty:
        raise ValueError("Training requires at least eight consecutive daily totals.")
    model = train_model(inputs, history.loc[inputs.index])
    tomorrow = history.index[-1] + pd.Timedelta(days=1)
    extended = history.reindex(history.index.union([tomorrow]))
    estimate = model.predict(features(extended).loc[[tomorrow]])[0]
    return tomorrow.date(), round(max(0, estimate))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["evaluate", "predict"])
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--period", choices=WINDOWS, default="validation",
                        help="Historical window for evaluate (default: validation)")
    args = parser.parse_args()
    try:
        history = read_history(args.data)
        if args.command == "predict":
            target, estimate = forecast_next(history)
            print(f"{target} forecast: {estimate:,} rentals")
            return
        rows = evaluate(history, args.period)
        print(f"{args.period} | {rows.index.min().date()} to {rows.index.max().date()} | {len(rows)} forecasts")
        for method in ["yesterday", "last_week", "ridge"]:
            error = mean_absolute_error(rows["actual"], rows[method])
            print(f"{method:>10}  MAE {error:,.1f} rentals/day")
        output = Path("outputs") / f"{args.period}.csv"
        output.parent.mkdir(exist_ok=True)
        rows.to_csv(output, index_label="date", float_format="%.3f")
        print(f"Daily predictions written to {output}")
    except (ValueError, OSError) as exc:
        parser.exit(1, f"Could not run forecast: {exc}\n")


if __name__ == "__main__":
    main()
