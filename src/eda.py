"""
Exploratory data analysis: distributions, correlations, and Information
Value (IV) — the standard first step when building a credit scorecard.

IV measures how well a feature separates defaults ("bad") from non-defaults
("good") independent of any model:
    IV < 0.02   -> not useful
    0.02 - 0.1  -> weak
    0.1  - 0.3  -> medium
    0.3  - 0.5  -> strong
    > 0.5       -> suspiciously strong (check for leakage)
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from src import config

sns.set_theme(style="whitegrid", rc={"axes.edgecolor": "#D0D5DD"})
PALETTE = {"good": "#2A9D8F", "bad": "#D64550", "primary": "#14213D", "accent": "#457B9D"}


def calculate_iv(df: pd.DataFrame, feature: str, target: str, bins: int = 10) -> float:
    d = df[[feature, target]].copy()
    if pd.api.types.is_numeric_dtype(d[feature]) and d[feature].nunique() > bins:
        d["bucket"] = pd.qcut(d[feature], q=bins, duplicates="drop")
    else:
        d["bucket"] = d[feature]
    grouped = d.groupby("bucket", observed=True)[target].agg(["count", "sum"])
    grouped.columns = ["total", "bad"]
    grouped["good"] = grouped["total"] - grouped["bad"]
    total_bad, total_good = grouped["bad"].sum(), grouped["good"].sum()
    # Laplace smoothing to avoid divide-by-zero in empty buckets
    pct_bad = (grouped["bad"] + 0.5) / (total_bad + 0.5 * len(grouped))
    pct_good = (grouped["good"] + 0.5) / (total_good + 0.5 * len(grouped))
    woe = np.log(pct_good / pct_bad)
    iv = ((pct_good - pct_bad) * woe).sum()
    return float(iv)


def iv_strength(iv: float) -> str:
    if iv < 0.02:
        return "Not useful"
    if iv < 0.1:
        return "Weak"
    if iv < 0.3:
        return "Medium"
    if iv < 0.5:
        return "Strong"
    return "Suspicious (check leakage)"


def plot_default_rate_by_bucket(df, col, ax, bins=8):
    d = df.copy()
    if bins:
        d["bucket"] = pd.qcut(d[col], bins, duplicates="drop")
        grp = d.groupby("bucket", observed=True)[config.TARGET].mean()
        grp.index = [f"{iv.left:.1f}-{iv.right:.1f}" for iv in grp.index]
    else:
        grp = d.groupby(col)[config.TARGET].mean()
    grp.plot(kind="bar", ax=ax, color=PALETTE["accent"])
    ax.set_title(f"Default rate by {col.replace('_', ' ')}", fontsize=11)
    ax.set_ylabel("Default rate")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=45)


def plot_default_rate_by_category(df, col, ax):
    grp = df.groupby(col)[config.TARGET].mean().sort_values(ascending=False)
    grp.plot(kind="barh", ax=ax, color=PALETTE["primary"])
    ax.set_title(f"Default rate by {col.replace('_', ' ')}", fontsize=11)
    ax.set_xlabel("Default rate")
    ax.invert_yaxis()


def main():
    df = pd.read_csv(config.RAW_DATA_PATH)
    print(f"Loaded {len(df):,} rows, {df.shape[1]} columns. Default rate: {df[config.TARGET].mean():.2%}")

    # ---------------- Information Value table ----------------
    rows = []
    for feat in config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES:
        iv = calculate_iv(df, feat, config.TARGET)
        rows.append({"feature": feat, "information_value": round(iv, 4), "strength": iv_strength(iv)})
    iv_df = pd.DataFrame(rows).sort_values("information_value", ascending=False).reset_index(drop=True)
    iv_df.to_csv(config.REPORTS_DIR / "iv_table.csv", index=False)
    print("\nInformation Value ranking:\n", iv_df.to_string(index=False))

    # ---------------- Default distribution ----------------
    plt.figure(figsize=(6, 5))
    counts = df[config.TARGET].value_counts().rename({0: "Repaid", 1: "Default"})
    ax = counts.plot(kind="bar", color=[PALETTE["good"], PALETTE["bad"]])
    plt.title("Loan Outcome Distribution")
    plt.ylabel("Number of applicants")
    plt.xticks(rotation=0)
    for p in ax.patches:
        ax.annotate(f"{p.get_height():,.0f}\n({p.get_height()/len(df):.1%})",
                     (p.get_x() + p.get_width() / 2, p.get_height()),
                     ha="center", va="bottom", fontsize=10)
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "default_distribution.png", dpi=150)
    plt.close()

    # ---------------- Correlation heatmap ----------------
    plt.figure(figsize=(12, 10))
    corr = df[config.NUMERIC_FEATURES + [config.TARGET]].corr()
    sns.heatmap(corr, cmap="RdBu_r", center=0, annot=False, linewidths=0.4, square=True)
    plt.title("Feature Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "correlation_heatmap.png", dpi=150)
    plt.close()

    # ---------------- Default rate drivers ----------------
    fig, axes = plt.subplots(2, 2, figsize=(13, 10))
    plot_default_rate_by_bucket(df, "debt_to_income_ratio", axes[0, 0], bins=8)
    plot_default_rate_by_bucket(df, "credit_utilization_pct", axes[0, 1], bins=8)
    plot_default_rate_by_bucket(df, "delinquencies_2yrs", axes[1, 0], bins=None)
    plot_default_rate_by_category(df, "loan_purpose", axes[1, 1])
    fig.suptitle("What Drives Default? Key Risk Factor Breakdown", fontsize=13, y=1.01)
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "default_rate_drivers.png", dpi=150, bbox_inches="tight")
    plt.close()

    # ---------------- Risk heatmap: DTI x Utilization ----------------
    heat_df = df.copy()
    heat_df["dti_bucket"] = pd.qcut(heat_df["debt_to_income_ratio"], 5, duplicates="drop")
    heat_df["util_bucket"] = pd.qcut(heat_df["credit_utilization_pct"], 5, duplicates="drop")
    pivot = heat_df.pivot_table(index="dti_bucket", columns="util_bucket",
                                 values=config.TARGET, aggfunc="mean", observed=True)
    pivot.index = [f"{iv.left:.2f}\u2013{iv.right:.2f}" for iv in pivot.index]
    pivot.columns = [f"{iv.left:.0f}\u2013{iv.right:.0f}%" for iv in pivot.columns]
    plt.figure(figsize=(9, 7))
    sns.heatmap(pivot, annot=True, fmt=".0%", cmap="Reds", linewidths=0.5, cbar_kws={"label": "Default rate"})
    plt.title("Portfolio Risk Heatmap: DTI vs Credit Utilization")
    plt.xlabel("Credit Utilization Bucket")
    plt.ylabel("Debt-to-Income Bucket")
    plt.tight_layout()
    plt.savefig(config.FIGURES_DIR / "risk_heatmap.png", dpi=150)
    plt.close()
    pivot.to_csv(config.REPORTS_DIR / "risk_heatmap_table.csv")

    print("\nEDA artifacts saved to reports/figures/ and reports/*.csv")


if __name__ == "__main__":
    main()
