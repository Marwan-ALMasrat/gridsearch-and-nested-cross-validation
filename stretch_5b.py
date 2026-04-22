"""
Module 5 Week B — Stretch: Hyperparameter Tuning & Nested Cross-Validation
===========================================================================
Part 1: Systematic hyperparameter tuning with GridSearchCV on RandomForest.
Part 2: Nested Cross-Validation to measure selection bias for RF and DT.

Prerequisite: Lab 5B base + Challenge Tier 1 (threshold sweep → best @ 0.35).

Run with:  python stretch_5b.py
"""

import os
import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    train_test_split,
)
from sklearn.metrics import f1_score


NUMERIC_FEATURES = [
    "tenure", "monthly_charges", "total_charges",
    "num_support_calls", "senior_citizen",
    "has_partner", "has_dependents", "contract_months",
]

BEST_THRESHOLD = 0.35   # carried over from Lab 5B Challenge Tier 1


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

def load_and_split(filepath="data/telecom_churn.csv", random_state=42):
    """Load the Petra Telecom dataset and produce an 80/20 stratified split.

    Args:
        filepath: Path to telecom_churn.csv.
        random_state: Seed for reproducibility.

    Returns:
        Tuple (X_train, X_test, y_train, y_test).
    """
    df = pd.read_csv(filepath)
    X = df[NUMERIC_FEATURES]
    y = df["churned"]
    return train_test_split(X, y, test_size=0.2, stratify=y,
                            random_state=random_state)


def f1_at_threshold_scorer(threshold=BEST_THRESHOLD):
    """Build a callable scorer that computes F1 at a fixed decision threshold.

    Args:
        threshold: Decision boundary (default: BEST_THRESHOLD from Tier 1).

    Returns:
        Callable scorer compatible with GridSearchCV (estimator, X, y).
    """
    def _score(estimator, X, y_true):
        y_prob = estimator.predict_proba(X)[:, 1]
        y_pred = (y_prob >= threshold).astype(int)
        return f1_score(y_true, y_pred, zero_division=0)
    return _score


# ---------------------------------------------------------------------------
# Part 1 — GridSearchCV
# ---------------------------------------------------------------------------

def run_grid_search(X_train, y_train, random_state=42):
    """Run exhaustive GridSearchCV over the defined parameter grid.

    Parameter grid (3 x 5 x 3 = 45 combos x 5 folds = 225 fits):
        n_estimators      : [50, 100, 200]
        max_depth         : [3, 5, 10, 20, None]
        min_samples_split : [2, 5, 10]

    Uses 5-fold StratifiedKFold and F1 scored at threshold=BEST_THRESHOLD.

    Args:
        X_train: Training feature matrix.
        y_train: Training labels.
        random_state: Seed for the inner CV splitter.

    Returns:
        Fitted GridSearchCV object.
    """
    param_grid = {
        "n_estimators":      [50, 100, 200],
        "max_depth":         [3, 5, 10, 20, None],
        "min_samples_split": [2, 5, 10],
    }

    rf = RandomForestClassifier(
        class_weight="balanced",
        random_state=random_state,
        n_jobs=-1,
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    scorer = f1_at_threshold_scorer()

    n_combos = (len(param_grid["n_estimators"])
                * len(param_grid["max_depth"])
                * len(param_grid["min_samples_split"]))
    print(f"  Grid: {n_combos} combos x 5 folds = {n_combos * 5} fits -- running...")

    grid = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        scoring=scorer,
        cv=cv,
        n_jobs=-1,
        refit=True,
        verbose=0,
        return_train_score=True,
    )
    grid.fit(X_train, y_train)

    print(f"  best_params_ : {grid.best_params_}")
    print(f"  best_score_  : {grid.best_score_:.4f}  (F1@{BEST_THRESHOLD}, inner CV mean)")
    return grid


def plot_heatmap(grid, output_path="results/part1_heatmap.png"):
    """Save a heatmap of mean CV F1 scores across max_depth x n_estimators.

    Fixes min_samples_split at the best value found by grid search and
    annotates each cell with its exact F1 score.

    Args:
        grid: Fitted GridSearchCV object.
        output_path: File path for the PNG output.
    """
    best_mss = grid.best_params_["min_samples_split"]

    results = pd.DataFrame(grid.cv_results_)
    mask = results["param_min_samples_split"] == best_mss
    subset = results[mask].copy()

    subset["param_max_depth"] = subset["param_max_depth"].apply(
        lambda x: "None" if x is None else int(x)
    )

    pivot = subset.pivot_table(
        index="param_max_depth",
        columns="param_n_estimators",
        values="mean_test_score",
    )

    depth_order = [d for d in [3, 5, 10, 20, "None"] if d in pivot.index]
    pivot = pivot.loc[depth_order]

    vmin = pivot.values.min() - 0.005
    vmax = pivot.values.max() + 0.005

    fig, ax = plt.subplots(figsize=(9, 6))
    im = ax.imshow(pivot.values, aspect="auto", cmap="YlOrRd",
                   vmin=vmin, vmax=vmax)

    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            val = pivot.values[i, j]
            color = "white" if val > vmin + 0.75 * (vmax - vmin) else "black"
            ax.text(j, i, f"{val:.3f}", ha="center", va="center",
                    fontsize=10, fontweight="bold", color=color)

    ax.set_xticks(range(len(pivot.columns)))
    ax.set_xticklabels([f"n={v}" for v in pivot.columns], fontsize=11)
    ax.set_yticks(range(len(pivot.index)))
    ax.set_yticklabels([f"depth={v}" for v in pivot.index], fontsize=11)
    ax.set_xlabel("n_estimators", fontsize=12)
    ax.set_ylabel("max_depth", fontsize=12)
    ax.set_title(
        f"Part 1 -- GridSearchCV: Mean CV F1@{BEST_THRESHOLD} "
        f"(max_depth x n_estimators)\n"
        f"min_samples_split fixed at best value = {best_mss}",
        fontsize=12, pad=14,
    )
    plt.colorbar(im, ax=ax, label=f"Mean CV F1@{BEST_THRESHOLD}")
    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_param_impact(grid, output_path="results/part1_param_impact.png"):
    """Save bar charts showing mean F1 for each value of every hyperparameter.

    Marginalises over the other two hyperparameters to isolate each one's
    individual contribution.

    Args:
        grid: Fitted GridSearchCV object.
        output_path: File path for the PNG output.
    """
    results = pd.DataFrame(grid.cv_results_)

    params = {
        "n_estimators":      "n_estimators",
        "max_depth":         "max_depth",
        "min_samples_split": "min_samples_split",
    }

    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    for ax, (param, label) in zip(axes, params.items()):
        col = f"param_{param}"
        grouped = (results.groupby(col)["mean_test_score"]
                   .mean()
                   .reset_index())
        grouped[col] = grouped[col].apply(
            lambda x: "None" if x is None else str(x)
        )
        bars = ax.bar(grouped[col].astype(str), grouped["mean_test_score"],
                      color="#3a7ebf", edgecolor="white", linewidth=0.8)
        for bar, val in zip(bars, grouped["mean_test_score"]):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.002,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9)
        ax.set_title(label, fontsize=12)
        ax.set_xlabel(label, fontsize=10)
        ax.set_ylabel(f"Mean F1@{BEST_THRESHOLD}" if ax == axes[0] else "")
        ax.set_ylim(results["mean_test_score"].min() - 0.03,
                    results["mean_test_score"].max() + 0.04)
        ax.grid(axis="y", alpha=0.35)

    fig.suptitle(
        "Part 1 -- Individual Hyperparameter Impact on Mean CV F1\n"
        "(marginalised over the other two hyperparameters)",
        fontsize=13, y=1.01,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_top_configs(grid, top_n=15,
                     output_path="results/part1_top_configs.png"):
    """Save a horizontal bar chart of the top-N configurations by mean CV F1.

    Args:
        grid: Fitted GridSearchCV object.
        top_n: Number of top configurations to display.
        output_path: File path for the PNG output.
    """
    results = pd.DataFrame(grid.cv_results_)
    top = results.nlargest(top_n, "mean_test_score").reset_index(drop=True)

    labels = []
    for _, row in top.iterrows():
        depth = row["param_max_depth"]
        depth = "None" if depth is None else int(depth)
        labels.append(
            f"n={int(row['param_n_estimators'])}  "
            f"depth={depth}  "
            f"mss={int(row['param_min_samples_split'])}"
        )

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#e07b39" if i == 0 else "#3a7ebf" for i in range(top_n)]
    bars = ax.barh(labels[::-1], top["mean_test_score"].values[::-1],
                   color=colors[::-1], edgecolor="white")

    for bar, val in zip(bars, top["mean_test_score"].values[::-1]):
        ax.text(bar.get_width() + 0.001,
                bar.get_y() + bar.get_height() / 2,
                f"{val:.4f}", va="center", fontsize=8.5)

    ax.set_xlabel(f"Mean CV F1@{BEST_THRESHOLD}", fontsize=11)
    ax.set_title(
        f"Part 1 -- Top {top_n} Hyperparameter Configurations\n"
        f"(orange = best overall)",
        fontsize=12,
    )
    ax.grid(axis="x", alpha=0.35)
    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ---------------------------------------------------------------------------
# Part 2 — Nested Cross-Validation
# ---------------------------------------------------------------------------

def run_nested_cv(X, y, model_name="RandomForest",
                  outer_random_state=99, inner_random_state=42):
    """Run nested CV for one model family and return per-fold scores.

    Outer loop : 5-fold StratifiedKFold (random_state=99, different from inner)
    Inner loop : GridSearchCV with 5-fold StratifiedKFold (random_state=42)

    For each outer fold:
        1. Fit GridSearchCV on the outer training set.
        2. Evaluate the best inner model on the outer test fold.
        3. Record inner best_score_ and outer test F1.

    Args:
        X: Full feature matrix (train + test combined).
        y: Full label vector.
        model_name: "RandomForest" or "DecisionTree".
        outer_random_state: Seed for the outer CV splitter.
        inner_random_state: Seed for the inner GridSearchCV splitter.

    Returns:
        Dict with keys:
            inner_scores (list[float]): best inner CV F1 per outer fold.
            outer_scores (list[float]): honest outer test F1 per outer fold.
            best_params  (list[dict]):  best params chosen per outer fold.
    """
    scorer = f1_at_threshold_scorer()

    if model_name == "RandomForest":
        estimator = RandomForestClassifier(
            class_weight="balanced",
            random_state=inner_random_state,
            n_jobs=-1,
        )
        param_grid = {
            "n_estimators":      [50, 100, 200],
            "max_depth":         [3, 5, 10, 20, None],
            "min_samples_split": [2, 5, 10],
        }
        n_inner = 45
    else:  # DecisionTree
        estimator = DecisionTreeClassifier(
            class_weight="balanced",
            random_state=inner_random_state,
        )
        param_grid = {
            "max_depth":         [3, 5, 10, 20, None],
            "min_samples_split": [2, 5, 10],
        }
        n_inner = 15

    total_fits = n_inner * 5 * 5
    print(f"  {n_inner} inner combos x 5 inner folds x 5 outer folds = {total_fits} fits")

    outer_cv = StratifiedKFold(n_splits=5, shuffle=True,
                               random_state=outer_random_state)
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True,
                               random_state=inner_random_state)

    X_arr = np.array(X)
    y_arr = np.array(y)

    inner_scores, outer_scores, best_params = [], [], []

    for fold, (train_idx, test_idx) in enumerate(
            outer_cv.split(X_arr, y_arr), start=1):

        X_tr, X_te = X_arr[train_idx], X_arr[test_idx]
        y_tr, y_te = y_arr[train_idx], y_arr[test_idx]

        inner_grid = GridSearchCV(
            estimator=estimator,
            param_grid=param_grid,
            scoring=scorer,
            cv=inner_cv,
            n_jobs=-1,
            refit=True,
        )
        inner_grid.fit(X_tr, y_tr)

        inner_f1 = inner_grid.best_score_
        inner_scores.append(inner_f1)

        y_prob = inner_grid.best_estimator_.predict_proba(X_te)[:, 1]
        y_pred = (y_prob >= BEST_THRESHOLD).astype(int)
        outer_f1 = f1_score(y_te, y_pred, zero_division=0)
        outer_scores.append(outer_f1)

        best_params.append(inner_grid.best_params_)

        print(f"  Fold {fold}:  inner={inner_f1:.4f}  "
              f"outer={outer_f1:.4f}  "
              f"gap={inner_f1 - outer_f1:+.4f}  "
              f"params={inner_grid.best_params_}")

    return {
        "inner_scores": inner_scores,
        "outer_scores": outer_scores,
        "best_params":  best_params,
    }


def print_nested_cv_table(rf_res, dt_res):
    """Print and save the nested CV comparison table to CSV.

    Args:
        rf_res: Results dict from run_nested_cv for Random Forest.
        dt_res: Results dict from run_nested_cv for Decision Tree.

    Returns:
        Tuple (rf_inner_mean, rf_outer_mean, dt_inner_mean, dt_outer_mean).
    """
    rf_inner = np.mean(rf_res["inner_scores"])
    rf_outer = np.mean(rf_res["outer_scores"])
    dt_inner = np.mean(dt_res["inner_scores"])
    dt_outer = np.mean(dt_res["outer_scores"])

    rows = [
        ("Inner best_score_ (mean over 5 folds)",    rf_inner,              dt_inner),
        ("Outer nested CV score (mean over 5 folds)", rf_outer,              dt_outer),
        ("Gap = inner - outer  (selection bias)",     rf_inner - rf_outer,   dt_inner - dt_outer),
    ]

    col_w = 44
    header = f"{'Metric':<{col_w}} {'Random Forest':>14} {'Decision Tree':>14}"
    sep = "-" * len(header)
    print(header)
    print(sep)
    for label, rf_val, dt_val in rows:
        print(f"{label:<{col_w}} {rf_val:>14.4f} {dt_val:>14.4f}")
    print(sep)

    df_table = pd.DataFrame({
        "Metric":         [r[0] for r in rows],
        "Random Forest":  [r[1] for r in rows],
        "Decision Tree":  [r[2] for r in rows],
    })
    csv_path = "results/part2_nested_cv_table.csv"
    df_table.to_csv(csv_path, index=False)
    print(f"\n  Saved: {csv_path}")

    return rf_inner, rf_outer, dt_inner, dt_outer


def plot_nested_cv_folds(rf_res, dt_res,
                         output_path="results/part2_fold_comparison.png"):
    """Save per-fold line plots showing inner vs outer F1 for both models.

    Args:
        rf_res: Results dict for Random Forest.
        dt_res: Results dict for Decision Tree.
        output_path: File path for the PNG output.
    """
    folds = list(range(1, 6))
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)

    for ax, res, title in zip(
            axes,
            [rf_res, dt_res],
            ["Random Forest", "Decision Tree"]):

        ax.plot(folds, res["inner_scores"], "o--",
                color="#e07b39", linewidth=2, markersize=8,
                label="Inner best_score_  (optimistic)")
        ax.plot(folds, res["outer_scores"], "s-",
                color="#3a7ebf", linewidth=2, markersize=8,
                label="Outer nested CV  (honest)")

        for f, inn, out in zip(folds, res["inner_scores"], res["outer_scores"]):
            mid = (inn + out) / 2
            ax.annotate(f"gap={inn - out:+.3f}",
                        xy=(f, mid), xytext=(f + 0.08, mid),
                        fontsize=8, color="#555555")

        ax.fill_between(folds, res["inner_scores"], res["outer_scores"],
                        alpha=0.12, color="#e07b39")

        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xlabel("Outer Fold", fontsize=11)
        ax.set_ylabel(f"F1 @ threshold={BEST_THRESHOLD}", fontsize=11)
        ax.set_xticks(folds)
        ax.legend(fontsize=9, loc="lower right")
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        "Part 2 -- Nested CV: Inner (optimistic) vs Outer (honest) F1 per Fold",
        fontsize=13, y=1.02,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_nested_cv_summary(rf_res, dt_res,
                           output_path="results/part2_bias_summary.png"):
    """Save a summary chart comparing inner, outer, and gap for both models.

    Left panel:  grouped bar chart of mean inner vs outer with error bars.
    Right panel: bar chart of the selection bias gap.

    Args:
        rf_res: Results dict for Random Forest.
        dt_res: Results dict for Decision Tree.
        output_path: File path for the PNG output.
    """
    rf_inner = np.mean(rf_res["inner_scores"])
    rf_outer = np.mean(rf_res["outer_scores"])
    dt_inner = np.mean(dt_res["inner_scores"])
    dt_outer = np.mean(dt_res["outer_scores"])

    rf_inner_std = np.std(rf_res["inner_scores"])
    rf_outer_std = np.std(rf_res["outer_scores"])
    dt_inner_std = np.std(dt_res["inner_scores"])
    dt_outer_std = np.std(dt_res["outer_scores"])

    fig = plt.figure(figsize=(13, 5))
    gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.35)

    # Left panel: grouped bar chart
    ax1 = fig.add_subplot(gs[0])
    x = np.array([0, 1])
    width = 0.32

    bars_inner = ax1.bar(x - width / 2,
                         [rf_inner, dt_inner], width,
                         label="Inner (optimistic)",
                         color="#e07b39", alpha=0.85, edgecolor="white",
                         yerr=[rf_inner_std, dt_inner_std], capsize=5)
    bars_outer = ax1.bar(x + width / 2,
                         [rf_outer, dt_outer], width,
                         label="Outer / honest",
                         color="#3a7ebf", alpha=0.85, edgecolor="white",
                         yerr=[rf_outer_std, dt_outer_std], capsize=5)

    for bar, val in zip(list(bars_inner) + list(bars_outer),
                        [rf_inner, dt_inner, rf_outer, dt_outer]):
        ax1.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.004,
                 f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    ax1.set_xticks(x)
    ax1.set_xticklabels(["Random Forest", "Decision Tree"], fontsize=11)
    ax1.set_ylabel(f"Mean F1 @ {BEST_THRESHOLD}", fontsize=11)
    ax1.set_title("Mean Inner vs Outer Score\n(error bars = +/-1 std across folds)",
                  fontsize=11)
    ax1.legend(fontsize=9)
    ax1.grid(axis="y", alpha=0.3)
    ax1.set_ylim(bottom=max(0, min(rf_outer, dt_outer) - 0.05))

    # Right panel: gap (selection bias)
    ax2 = fig.add_subplot(gs[1])
    gaps = [rf_inner - rf_outer, dt_inner - dt_outer]
    bar2 = ax2.bar(["Random Forest", "Decision Tree"], gaps,
                   color=["#3a7ebf", "#e07b39"],
                   alpha=0.85, edgecolor="white", width=0.45)

    for bar, val in zip(bar2, gaps):
        ax2.text(bar.get_x() + bar.get_width() / 2,
                 bar.get_height() + 0.001,
                 f"+{val:.4f}", ha="center", va="bottom",
                 fontsize=11, fontweight="bold")

    ax2.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax2.set_ylabel("Gap = inner - outer  (selection bias)", fontsize=11)
    ax2.set_title("Selection Bias by Model Family\n(larger = more overestimation)",
                  fontsize=11)
    ax2.grid(axis="y", alpha=0.3)
    ax2.set_ylim(0, max(gaps) * 1.4)

    fig.suptitle("Part 2 -- Nested CV: Selection Bias Summary",
                 fontsize=13, y=1.02)
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


def plot_nested_cv_boxplot(rf_res, dt_res,
                           output_path="results/part2_score_distribution.png"):
    """Save box plots of inner and outer F1 distributions across outer folds.

    Args:
        rf_res: Results dict for Random Forest.
        dt_res: Results dict for Decision Tree.
        output_path: File path for the PNG output.
    """
    fig, axes = plt.subplots(1, 2, figsize=(11, 5), sharey=True)

    for ax, res, title in zip(
            axes,
            [rf_res, dt_res],
            ["Random Forest", "Decision Tree"]):

        data = [res["inner_scores"], res["outer_scores"]]
        bp = ax.boxplot(data, patch_artist=True,
                        medianprops={"color": "black", "linewidth": 2},
                        widths=0.45)

        palette = ["#e07b39", "#3a7ebf"]
        for patch, color in zip(bp["boxes"], palette):
            patch.set_facecolor(color)
            patch.set_alpha(0.75)

        rng = np.random.default_rng(0)
        for i, (scores, color) in enumerate(zip(data, palette), start=1):
            jitter = rng.uniform(-0.08, 0.08, len(scores))
            ax.scatter([i + j for j in jitter], scores,
                       color=color, s=50, zorder=5, edgecolors="white",
                       linewidths=0.5)

        ax.set_xticks([1, 2])
        ax.set_xticklabels(["Inner\n(optimistic)", "Outer\n(honest)"],
                           fontsize=11)
        ax.set_ylabel(f"F1 @ {BEST_THRESHOLD}" if ax == axes[0] else "")
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.grid(axis="y", alpha=0.3)

    fig.suptitle(
        "Part 2 -- Score Distribution Across Outer Folds\n"
        "Inner scores consistently exceed honest outer scores",
        fontsize=12, y=1.02,
    )
    plt.tight_layout()
    plt.savefig(output_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {output_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    """Orchestrate Part 1 (GridSearchCV) and Part 2 (Nested CV).

    Outputs written to results/:
        Part 1:
            part1_heatmap.png         -- F1 across max_depth x n_estimators
            part1_param_impact.png    -- marginal effect of each hyperparameter
            part1_top_configs.png     -- top-15 configurations ranked by F1
        Part 2:
            part2_nested_cv_table.csv -- inner vs outer means for RF and DT
            part2_fold_comparison.png -- per-fold line plots
            part2_bias_summary.png    -- grouped bar + gap chart
            part2_score_distribution.png -- box plots of score distributions
    """
    os.makedirs("results", exist_ok=True)

    # Load data
    X_train, X_test, y_train, y_test = load_and_split()
    print(f"Train: {len(X_train)}  Test: {len(X_test)}  "
          f"Churn rate (train): {y_train.mean():.2%}")
    print(f"Decision threshold carried over from Tier 1: {BEST_THRESHOLD}\n")

    # =========================================================================
    # PART 1 -- GridSearchCV
    # =========================================================================
    print("=" * 62)
    print("  PART 1 -- GridSearchCV")
    print("=" * 62)

    grid = run_grid_search(X_train, y_train)

    print("\n--- Part 1 Visualizations ---")
    plot_heatmap(grid)
    plot_param_impact(grid)
    plot_top_configs(grid)

    # =========================================================================
    # PART 2 -- Nested Cross-Validation
    # =========================================================================
    print("\n" + "=" * 62)
    print("  PART 2 -- Nested Cross-Validation")
    print("=" * 62)
    print("  Outer CV: random_state=99  (intentionally different from inner=42)")

    # Combine full dataset -- outer folds serve as the honest held-out set
    X_full = pd.concat([X_train, X_test], ignore_index=True)
    y_full = pd.concat([y_train, y_test], ignore_index=True)

    print("\n--- Random Forest ---")
    rf_res = run_nested_cv(X_full, y_full, model_name="RandomForest")

    print("\n--- Decision Tree ---")
    dt_res = run_nested_cv(X_full, y_full, model_name="DecisionTree")

    print("\n--- Nested CV Comparison Table ---")
    rf_inner, rf_outer, dt_inner, dt_outer = print_nested_cv_table(rf_res, dt_res)

    print("\n--- Part 2 Visualizations ---")
    plot_nested_cv_folds(rf_res, dt_res)
    plot_nested_cv_summary(rf_res, dt_res)
    plot_nested_cv_boxplot(rf_res, dt_res)

    # =========================================================================
    # Summary
    # =========================================================================
    print("\n" + "=" * 62)
    print("  All outputs saved to results/")
    print("  Part 1 plots  : part1_heatmap.png")
    print("                  part1_param_impact.png")
    print("                  part1_top_configs.png")
    print("  Part 2 outputs: part2_nested_cv_table.csv")
    print("                  part2_fold_comparison.png")
    print("                  part2_bias_summary.png")
    print("                  part2_score_distribution.png")
    print("=" * 62)


if __name__ == "__main__":
    main()