"""
chart_gallery.py
Generate a portfolio-ready gallery of common chart types (EDA + ML visuals)
using Pandas + Matplotlib only.

Run:
  python chart_gallery.py

Outputs:
  charts/*.png
  charts/index.html
"""

from __future__ import annotations

import os
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


OUTDIR = "charts"


def ensure_outdir() -> None:
    os.makedirs(OUTDIR, exist_ok=True)


def save(fig: plt.Figure, filename: str) -> str:
    path = os.path.join(OUTDIR, filename)
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-x))


def standardize(X: np.ndarray) -> np.ndarray:
    mu = X.mean(axis=0, keepdims=True)
    sd = X.std(axis=0, keepdims=True)
    sd = np.where(sd == 0, 1, sd)
    return (X - mu) / sd


def roc_curve_from_scores(y_true: np.ndarray, scores: np.ndarray, n: int = 200) -> tuple[np.ndarray, np.ndarray]:
    thresholds = np.linspace(scores.max(), scores.min(), n)
    tpr, fpr = [], []
    P = (y_true == 1).sum()
    N = (y_true == 0).sum()
    for thr in thresholds:
        y_pred = (scores >= thr).astype(int)
        TP = ((y_pred == 1) & (y_true == 1)).sum()
        FP = ((y_pred == 1) & (y_true == 0)).sum()
        tpr.append(TP / P if P else 0.0)
        fpr.append(FP / N if N else 0.0)
    return np.array(fpr), np.array(tpr)


def pr_curve_from_scores(y_true: np.ndarray, scores: np.ndarray, n: int = 200) -> tuple[np.ndarray, np.ndarray]:
    thresholds = np.linspace(scores.max(), scores.min(), n)
    precision, recall = [], []
    P = (y_true == 1).sum()
    for thr in thresholds:
        y_pred = (scores >= thr).astype(int)
        TP = ((y_pred == 1) & (y_true == 1)).sum()
        FP = ((y_pred == 1) & (y_true == 0)).sum()
        prec = TP / (TP + FP) if (TP + FP) else 1.0
        rec = TP / P if P else 0.0
        precision.append(prec)
        recall.append(rec)
    return np.array(recall), np.array(precision)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    # [[TN, FP],
    #  [FN, TP]]
    TN = ((y_true == 0) & (y_pred == 0)).sum()
    FP = ((y_true == 0) & (y_pred == 1)).sum()
    FN = ((y_true == 1) & (y_pred == 0)).sum()
    TP = ((y_true == 1) & (y_pred == 1)).sum()
    return np.array([[TN, FP], [FN, TP]])


def kmeans_simple(X: np.ndarray, k: int = 3, iters: int = 30, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    # init centroids from random points
    idx = rng.choice(len(X), size=k, replace=False)
    centroids = X[idx].copy()

    for _ in range(iters):
        # assign
        dists = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        labels = dists.argmin(axis=1)
        # update
        new_centroids = np.array([X[labels == j].mean(axis=0) if (labels == j).any() else centroids[j] for j in range(k)])
        if np.allclose(new_centroids, centroids):
            centroids = new_centroids
            break
        centroids = new_centroids

    return labels, centroids


def make_synthetic_data(seed: int = 7) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)

    # E-commerce-ish time series data for EDA charts
    days = pd.date_range("2025-01-01", periods=220, freq="D")
    categories = ["Electronics", "Home", "Fitness", "Office"]

    df = pd.DataFrame(
        {
            "date": np.repeat(days, len(categories)),
            "category": categories * len(days),
            "sales": np.clip(rng.normal(320, 85, len(days) * len(categories)), 20, None),
            "orders": np.clip(rng.normal(42, 12, len(days) * len(categories)), 1, None).round().astype(int),
        }
    )
    df["month"] = df["date"].dt.to_period("M").astype(str)
    df["aov"] = df["sales"] / df["orders"]

    # ML dataset (binary classification + clustering)
    n = 600
    X = rng.normal(0, 1, size=(n, 4))
    # Create a non-trivial boundary
    logits = 1.2 * X[:, 0] - 0.9 * X[:, 1] + 0.6 * X[:, 2] - 0.2 * X[:, 3] + rng.normal(0, 0.6, size=n)
    probs = sigmoid(logits)
    y = (probs > 0.5).astype(int)

    ml = pd.DataFrame(X, columns=["x1", "x2", "x3", "x4"])
    ml["y"] = y
    ml["score"] = probs  # pretend "model score"

    return df, ml


def build_index_html(items: list[tuple[str, str]]) -> None:
    # items: (filename, title)
    html = [
        "<!doctype html><html><head><meta charset='utf-8'>",
        "<title>Chart Gallery</title>",
        "<style>",
        "body{font-family:Arial, sans-serif; margin:24px;}",
        "h1{margin-bottom:8px;}",
        ".grid{display:grid; grid-template-columns:repeat(auto-fit, minmax(320px, 1fr)); gap:18px;}",
        ".card{border:1px solid #ddd; border-radius:10px; padding:12px; background:#fff;}",
        ".card img{width:100%; height:auto; border-radius:8px;}",
        ".title{font-weight:600; margin:8px 0 10px;}",
        "</style></head><body>",
        "<h1>📊 Chart Gallery (Pandas + Matplotlib)</h1>",
        "<p>Generated by <code>chart_gallery.py</code>. Each chart is saved as a PNG for GitHub readme use.</p>",
        "<div class='grid'>",
    ]
    for fn, title in items:
        html.append("<div class='card'>")
        html.append(f"<div class='title'>{title}</div>")
        html.append(f"<img src='{fn}' alt='{title}'>")
        html.append("</div>")
    html += ["</div></body></html>"]

    with open(os.path.join(OUTDIR, "index.html"), "w", encoding="utf-8") as f:
        f.write("\n".join(html))


def main() -> None:
    ensure_outdir()
    df, ml = make_synthetic_data()

    outputs: list[tuple[str, str]] = []

    # ------------------------
    # 1) Line chart (trend)
    # ------------------------
    monthly = df.groupby("month", as_index=False)["sales"].sum().sort_values("month")
    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(monthly["month"], monthly["sales"], marker="o")
    ax.set_title("Monthly Sales Trend (Line)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Total Sales")
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate(rotation=45)
    outputs.append((os.path.basename(save(fig, "01_line_monthly_sales.png")), "Line: Monthly Sales Trend"))

    # ------------------------
    # 2) Area chart
    # ------------------------
    monthly_cat = (
        df.groupby(["month", "category"], as_index=False)["sales"].sum()
        .pivot(index="month", columns="category", values="sales")
        .fillna(0)
        .sort_index()
    )
    fig, ax = plt.subplots(figsize=(9, 4.8))
    monthly_cat.plot(kind="area", ax=ax)
    ax.set_title("Monthly Sales by Category (Area)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Sales")
    ax.grid(True, alpha=0.3)
    fig.autofmt_xdate(rotation=45)
    outputs.append((os.path.basename(save(fig, "02_area_sales_by_category.png")), "Area: Sales by Category"))

    # ------------------------
    # 3) Bar chart
    # ------------------------
    by_cat = df.groupby("category", as_index=False)["sales"].sum().sort_values("sales", ascending=False)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.bar(by_cat["category"], by_cat["sales"])
    ax.set_title("Total Sales by Category (Bar)")
    ax.set_xlabel("Category")
    ax.set_ylabel("Sales")
    ax.grid(True, axis="y", alpha=0.3)
    outputs.append((os.path.basename(save(fig, "03_bar_total_sales_by_category.png")), "Bar: Total Sales by Category"))

    # ------------------------
    # 4) Stacked bar chart
    # ------------------------
    stacked = (
        df.groupby(["month", "category"], as_index=False)["sales"].sum()
        .pivot(index="month", columns="category", values="sales")
        .fillna(0)
        .sort_index()
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    stacked.plot(kind="bar", stacked=True, ax=ax)
    ax.set_title("Monthly Sales by Category (Stacked Bar)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Sales")
    ax.grid(True, axis="y", alpha=0.3)
    fig.autofmt_xdate(rotation=45)
    outputs.append((os.path.basename(save(fig, "04_stacked_bar_monthly_sales.png")), "Stacked Bar: Monthly Sales by Category"))

    # ------------------------
    # 5) Scatter plot (ML-like)
    # ------------------------
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.scatter(ml["x1"], ml["x2"], alpha=0.7)
    ax.set_title("Scatter: Feature Space (x1 vs x2)")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.grid(True, alpha=0.25)
    outputs.append((os.path.basename(save(fig, "05_scatter_x1_x2.png")), "Scatter: x1 vs x2"))

    # ------------------------
    # 6) Bubble chart
    # ------------------------
    sizes = (np.abs(ml["x3"]) * 120 + 10).clip(10, 280)
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.scatter(ml["x1"], ml["x2"], s=sizes, alpha=0.6)
    ax.set_title("Bubble: x1 vs x2 (size = |x3|)")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.grid(True, alpha=0.25)
    outputs.append((os.path.basename(save(fig, "06_bubble_x1_x2_size_x3.png")), "Bubble: Size Encodes Feature"))

    # ------------------------
    # 7) Histogram
    # ------------------------
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.hist(df["aov"], bins=30)
    ax.set_title("Histogram: Average Order Value (AOV)")
    ax.set_xlabel("AOV")
    ax.set_ylabel("Frequency")
    ax.grid(True, axis="y", alpha=0.3)
    outputs.append((os.path.basename(save(fig, "07_hist_aov.png")), "Histogram: AOV Distribution"))

    # ------------------------
    # 8) Boxplot (by category)
    # ------------------------
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    groups = [df.loc[df["category"] == c, "aov"].values for c in sorted(df["category"].unique())]
    ax.boxplot(groups, tick_labels=sorted(df["category"].unique()))
    ax.set_title("Boxplot: AOV by Category")
    ax.set_xlabel("Category")
    ax.set_ylabel("AOV")
    ax.grid(True, axis="y", alpha=0.3)
    outputs.append((os.path.basename(save(fig, "08_boxplot_aov_by_category.png")), "Boxplot: AOV by Category"))

    # ------------------------
    # 9) Violin plot
    # ------------------------
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    vp = ax.violinplot(groups, showmeans=True, showextrema=True)
    ax.set_title("Violin: AOV by Category")
    ax.set_xlabel("Category")
    ax.set_ylabel("AOV")
    ax.set_xticks(range(1, len(groups) + 1))
    ax.set_xticklabels(sorted(df["category"].unique()))
    ax.grid(True, axis="y", alpha=0.3)
    outputs.append((os.path.basename(save(fig, "09_violin_aov_by_category.png")), "Violin: AOV by Category"))

    # ------------------------
    # 10) Pie chart (category share)
    # ------------------------
    fig, ax = plt.subplots(figsize=(6.2, 6.2))
    ax.pie(by_cat["sales"], labels=by_cat["category"], autopct="%1.1f%%")
    ax.set_title("Pie: Sales Share by Category")
    outputs.append((os.path.basename(save(fig, "10_pie_sales_share.png")), "Pie: Sales Share"))

    # ------------------------
    # 11) Correlation heatmap
    # ------------------------
    corr = ml[["x1", "x2", "x3", "x4", "score"]].corr()
    fig, ax = plt.subplots(figsize=(6.8, 5.8))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_title("Heatmap: Feature Correlations")
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.columns)
    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")
    fig.colorbar(im, ax=ax, label="Correlation")
    outputs.append((os.path.basename(save(fig, "11_heatmap_correlations.png")), "Heatmap: Correlations"))

    # ------------------------
    # 12) Time-series with rolling average
    # ------------------------
    daily = df.groupby("date", as_index=False)["sales"].sum().sort_values("date")
    daily["ma7"] = daily["sales"].rolling(7).mean()
    daily["ma30"] = daily["sales"].rolling(30).mean()

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.plot(daily["date"], daily["sales"], linewidth=1, label="Daily sales")
    ax.plot(daily["date"], daily["ma7"], linewidth=2, label="MA(7)")
    ax.plot(daily["date"], daily["ma30"], linewidth=2, label="MA(30)")
    ax.set_title("Daily Sales with Rolling Averages")
    ax.set_xlabel("Date")
    ax.set_ylabel("Sales")
    ax.grid(True, alpha=0.3)
    ax.legend()
    outputs.append((os.path.basename(save(fig, "12_timeseries_rolling_avg.png")), "Time Series: Rolling Averages"))

    # ------------------------
    # 13) Log-scale chart
    # ------------------------
    # Create a heavy-tailed variable
    heavy = np.exp(np.random.default_rng(1).normal(2.5, 1.0, size=600))
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.hist(heavy, bins=40)
    ax.set_yscale("log")
    ax.set_title("Histogram with Log Y-Scale (Heavy Tail Example)")
    ax.set_xlabel("Value")
    ax.set_ylabel("Count (log scale)")
    ax.grid(True, axis="y", alpha=0.3)
    outputs.append((os.path.basename(save(fig, "13_hist_logscale.png")), "Histogram: Log Scale"))

    # ------------------------
    # 14) Confusion matrix (classification visual)
    # ------------------------
    # predicted labels from score
    y_true = ml["y"].to_numpy()
    scores = ml["score"].to_numpy()
    y_pred = (scores >= 0.5).astype(int)

    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(5.8, 5))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_title("Confusion Matrix")
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["Pred 0", "Pred 1"])
    ax.set_yticklabels(["True 0", "True 1"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    fig.colorbar(im, ax=ax)
    outputs.append((os.path.basename(save(fig, "14_confusion_matrix.png")), "ML: Confusion Matrix"))

    # ------------------------
    # 15) ROC curve
    # ------------------------
    fpr, tpr = roc_curve_from_scores(y_true, scores)
    fig, ax = plt.subplots(figsize=(6.8, 5))
    ax.plot(fpr, tpr, label="ROC")
    ax.plot([0, 1], [0, 1], linestyle="--", label="Random")
    ax.set_title("ROC Curve")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.grid(True, alpha=0.3)
    ax.legend()
    outputs.append((os.path.basename(save(fig, "15_roc_curve.png")), "ML: ROC Curve"))

    # ------------------------
    # 16) Precision-Recall curve
    # ------------------------
    recall, precision = pr_curve_from_scores(y_true, scores)
    fig, ax = plt.subplots(figsize=(6.8, 5))
    ax.plot(recall, precision)
    ax.set_title("Precision-Recall Curve")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.grid(True, alpha=0.3)
    outputs.append((os.path.basename(save(fig, "16_pr_curve.png")), "ML: Precision–Recall Curve"))

    # ------------------------
    # 17) Clustering scatter (K-means style)
    # ------------------------
    X = ml[["x1", "x2"]].to_numpy()
    Xs = standardize(X)
    labels, centroids = kmeans_simple(Xs, k=3, iters=40, seed=7)

    fig, ax = plt.subplots(figsize=(6.8, 5.4))
    # plot points per cluster without choosing explicit colors
    for c in np.unique(labels):
        pts = Xs[labels == c]
        ax.scatter(pts[:, 0], pts[:, 1], alpha=0.7, label=f"Cluster {c}")
    ax.scatter(centroids[:, 0], centroids[:, 1], marker="X", s=180, label="Centroids")
    ax.set_title("Clustering Visualization (Simple K-Means)")
    ax.set_xlabel("x1 (standardized)")
    ax.set_ylabel("x2 (standardized)")
    ax.grid(True, alpha=0.25)
    ax.legend()
    outputs.append((os.path.basename(save(fig, "17_kmeans_clusters.png")), "ML: K-Means Clusters"))

    # ------------------------
    # Build HTML index
    # ------------------------
    build_index_html(outputs)

    print(f"Saved {len(outputs)} charts to ./{OUTDIR}/")
    print(f"Open: {OUTDIR}/index.html")


if __name__ == "__main__":
    main()
