from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def _pick_column(df: pd.DataFrame, candidates: Sequence[str]) -> str | None:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def load_data(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    date_col = _pick_column(df, ["dteday", "date", "datetime"])
    if date_col is None:
        raise ValueError("Could not find a date column (expected one of: dteday, date, datetime).")

    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).sort_values(date_col)
    df = df.set_index(date_col)
    return df


def _plot_series_by_year_on_fixed_axis(
    ax: plt.Axes,
    series: pd.Series,
    title: str,
    ylabel: str,
) -> None:
    years = sorted(series.index.year.unique())
    colors = plt.get_cmap("tab10", max(len(years), 1))

    for i, year in enumerate(years):
        yearly = series[series.index.year == year].sort_index()
        fixed_dates = pd.to_datetime(
            {
                "year": 2000,
                "month": yearly.index.month,
                "day": yearly.index.day,
            },
            errors="coerce",
        )
        mask = (~fixed_dates.isna()).to_numpy()
        ax.plot(
            fixed_dates[mask],
            yearly.iloc[mask],
            linewidth=1.4,
            color=colors(i),
            label=str(year),
        )

    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.xaxis.set_major_locator(mdates.MonthLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.set_xlim(pd.Timestamp("2000-01-01"), pd.Timestamp("2000-12-31"))
    ax.grid(alpha=0.3)
    ax.legend(title="Year", ncol=min(4, max(1, len(years))))


def plot_basic_views(df: pd.DataFrame) -> None:
    rentals_col = _pick_column(df, ["cnt", "total", "rentals"])
    if rentals_col is None:
        raise ValueError("Could not find rentals column (expected one of: cnt, total, rentals).")

    temp_col = _pick_column(df, ["temp", "atemp"])
    multi_year = df.index.year.nunique() > 1

    fig, axes = plt.subplots(3, 1, figsize=(12, 12), constrained_layout=True)

    if multi_year:
        _plot_series_by_year_on_fixed_axis(
            ax=axes[0],
            series=df[rentals_col],
            title="Rentals per Day (Overlaid by Year)",
            ylabel="Rentals",
        )
    else:
        axes[0].plot(df.index, df[rentals_col], color="tab:blue", linewidth=1.2)
        axes[0].set_title("Rentals per Day")
        axes[0].set_ylabel("Rentals")
        axes[0].grid(alpha=0.3)

    rolling = df[rentals_col].rolling(7, min_periods=1).mean()
    if multi_year:
        _plot_series_by_year_on_fixed_axis(
            ax=axes[1],
            series=rolling,
            title="7-Day Rolling Average of Rentals (Overlaid by Year)",
            ylabel="Rentals (avg)",
        )
    else:
        axes[1].plot(df.index, rolling, color="tab:orange", linewidth=1.5)
        axes[1].set_title("7-Day Rolling Average of Rentals")
        axes[1].set_ylabel("Rentals (avg)")
        axes[1].grid(alpha=0.3)

    values = df[rentals_col].to_numpy(dtype=float)
    bins = max(10, int(np.sqrt(len(values))))
    axes[2].hist(values, bins=bins, color="tab:green", edgecolor="black", alpha=0.8)
    axes[2].set_title("Distribution of Daily Rentals")
    axes[2].set_xlabel("Daily rentals")
    axes[2].set_ylabel("Frequency")
    axes[2].grid(alpha=0.2)

    if temp_col is not None:
        fig2, ax2 = plt.subplots(figsize=(8, 6), constrained_layout=True)
        ax2.scatter(df[temp_col], df[rentals_col], s=10, alpha=0.5, color="tab:purple")
        ax2.set_title(f"{rentals_col} vs {temp_col}")
        ax2.set_xlabel(temp_col)
        ax2.set_ylabel(rentals_col)
        ax2.grid(alpha=0.3)

    plt.show()


def fit_single_feature_regression(
    df: pd.DataFrame,
    feature_column: str,
    target_column: str,
) -> dict:
    x = df[[feature_column]]
    y = df[target_column]

    model = LinearRegression()
    model.fit(x, y)
    predictions = model.predict(x)

    corr = float(np.corrcoef(df[feature_column], y)[0, 1])

    return {
        "model": model,
        "predictions": predictions,
        "intercept": float(model.intercept_),
        "slope": float(model.coef_[0]),
        "r2": float(r2_score(y, predictions)),
        "rmse": float(mean_squared_error(y, predictions) ** 0.5),
        "mae": float(mean_absolute_error(y, predictions)),
        "corr": corr,
        "n": int(len(df)),
    }


def fit_feature_regressions(
    df: pd.DataFrame,
    feature_columns: Sequence[str],
    target_column: str,
) -> dict[str, dict]:
    results: dict[str, dict] = {}
    for feature in feature_columns:
        results[feature] = fit_single_feature_regression(df, feature, target_column)
    return results


def make_regression_summary(regression_results: dict[str, dict]) -> pd.DataFrame:
    rows = [
        {
            "feature": feature,
            "intercept": values["intercept"],
            "slope": values["slope"],
            "r2": values["r2"],
            "rmse": values["rmse"],
            "mae": values["mae"],
            "corr": values["corr"],
            "n": values["n"],
        }
        for feature, values in regression_results.items()
    ]
    return pd.DataFrame(rows).sort_values("r2", ascending=False).reset_index(drop=True)


def format_regression_stats(regression_stats: dict) -> str:
    return (
        f"n = {regression_stats['n']}\n"
        f"intercept = {regression_stats['intercept']:.2f}\n"
        f"slope = {regression_stats['slope']:.2f}\n"
        f"R^2 = {regression_stats['r2']:.4f}\n"
        f"RMSE = {regression_stats['rmse']:.2f}\n"
        f"MAE = {regression_stats['mae']:.2f}\n"
        f"corr = {regression_stats['corr']:.4f}"
    )


def plot_regression_line(
    df: pd.DataFrame,
    feature_column: str,
    target_column: str,
    regression_stats: dict,
    title: str,
    show_stats: bool = True,
) -> None:
    x_values = df[feature_column].values
    sort_order = np.argsort(x_values)
    sorted_x = x_values[sort_order]
    sorted_y_hat = regression_stats["predictions"][sort_order]

    plt.figure(figsize=(8, 5))
    plt.scatter(df[feature_column], df[target_column], alpha=0.45, label="Daily observations")
    plt.plot(sorted_x, sorted_y_hat, color="red", linewidth=2, label="Linear fit")

    if show_stats:
        plt.text(
            0.02,
            0.98,
            format_regression_stats(regression_stats),
            transform=plt.gca().transAxes,
            va="top",
            ha="left",
            fontsize=10,
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="gray"),
        )

    plt.title(title)
    plt.xlabel(feature_column)
    plt.ylabel(f"Count ({target_column})")
    plt.tight_layout()
    plt.show()


def plot_regression_line_with_groups(
    df: pd.DataFrame,
    feature_column: str,
    target_column: str,
    regression_stats: dict,
    group_true_mask: pd.Series | np.ndarray,
    true_label: str,
    false_label: str,
    true_color: str,
    false_color: str,
    title: str,
    show_stats: bool = True,
) -> None:
    x_values = df[feature_column].values
    y_values = df[target_column].values

    group_true_mask = np.asarray(group_true_mask, dtype=bool)
    if len(group_true_mask) != len(df):
        raise ValueError("group_true_mask must have same length as df")

    group_false_mask = ~group_true_mask

    x_true = x_values[group_true_mask]
    y_true = y_values[group_true_mask]
    x_false = x_values[group_false_mask]
    y_false = y_values[group_false_mask]

    if len(x_true) < 2 or len(x_false) < 2:
        raise ValueError("Each group must have at least 2 rows to fit a regression line")

    true_df = df.loc[group_true_mask, [feature_column, target_column]]
    false_df = df.loc[group_false_mask, [feature_column, target_column]]
    true_stats = fit_single_feature_regression(true_df, feature_column, target_column)
    false_stats = fit_single_feature_regression(false_df, feature_column, target_column)

    true_order = np.argsort(x_true)
    false_order = np.argsort(x_false)
    true_line_x = x_true[true_order]
    false_line_x = x_false[false_order]
    true_line_y = true_stats["model"].predict(pd.DataFrame({feature_column: true_line_x}))
    false_line_y = false_stats["model"].predict(pd.DataFrame({feature_column: false_line_x}))

    plt.figure(figsize=(8, 5))
    plt.scatter(
        x_values[group_true_mask],
        y_values[group_true_mask],
        alpha=0.55,
        color=true_color,
        label=true_label,
    )
    plt.scatter(
        x_values[group_false_mask],
        y_values[group_false_mask],
        alpha=0.55,
        color=false_color,
        label=false_label,
    )
    plt.plot(true_line_x, true_line_y, color=true_color, linewidth=2.5, label=f"{true_label} fit")
    plt.plot(false_line_x, false_line_y, color=false_color, linewidth=2.5, label=f"{false_label} fit")

    if show_stats:
        true_stats_text = "\n".join(
            [
                f"{true_label}",
                format_regression_stats(true_stats),
            ]
        )
        false_stats_text = "\n".join(
            [
                f"{false_label}",
                format_regression_stats(false_stats),
            ]
        )

        plt.text(
            0.02,
            0.98,
            true_stats_text,
            transform=plt.gca().transAxes,
            va="top",
            ha="left",
            fontsize=10,
            bbox=dict(facecolor="white", alpha=0.85, edgecolor=true_color),
        )
        plt.text(
            0.02,
            0.58,
            false_stats_text,
            transform=plt.gca().transAxes,
            va="top",
            ha="left",
            fontsize=10,
            bbox=dict(facecolor="white", alpha=0.85, edgecolor=false_color),
        )

    plt.title(title)
    plt.xlabel(feature_column)
    plt.ylabel(f"Count ({target_column})")
    plt.tight_layout()
    plt.show()
