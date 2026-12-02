"""
train_model.py
End-to-end training, evaluation, cross-validation, visualization, and model serialization
for the Medical Insurance Cost Prediction (ML Regression) college project.
"""

import json
import os
import pickle
import sys
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

# Ensure src/ is importable
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SRC_DIR)
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

from ml_engine import (
    InsurancePreprocessor,
    InsurancePipeline,
    LinearRegressionModel,
    RidgeRegressionModel,
    PolynomialRidgeModel,
    DecisionTreeRegressorModel,
    RandomForestRegressorModel,
    GradientBoostingRegressorModel,
    train_test_split,
    cross_validate_r2,
    r2_score,
    mean_absolute_error,
    root_mean_squared_error,
    mean_absolute_percentage_error,
)

# Visual style palette (Teal-Slate Clinical Analytics Theme)
PRIMARY = "#0F4C5C"
SECONDARY = "#2B7A78"
ACCENT = "#E36414"
MUTED = "#64748B"
BG_LIGHT = "#F8FAFC"

plt.rcParams.update(
    {
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#CBD5E1",
        "axes.labelcolor": "#1E293B",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#0F172A",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.grid": True,
        "grid.color": "#E2E8F0",
        "grid.alpha": 0.7,
    }
)


def generate_eda_plots(df: pd.DataFrame, out_dir: str):
    # 1. Charges distribution & Age vs Charges by Smoker
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)

    for label, color in [("no", SECONDARY), ("yes", ACCENT)]:
        subset = df[df["smoker"] == label]["charges"]
        axes[0].hist(subset, bins=28, alpha=0.65, color=color, edgecolor="white", label=f"Smoker: {label.title()}")
    axes[0].set_title("Annual Insurance Charges by Smoking Status")
    axes[0].set_xlabel("Annual Charges (USD)")
    axes[0].set_ylabel("Policyholder Count")
    axes[0].legend(frameon=True)

    non_smk = df[df["smoker"] == "no"]
    smk_non_obese = df[(df["smoker"] == "yes") & (df["bmi"] < 30)]
    smk_obese = df[(df["smoker"] == "yes") & (df["bmi"] >= 30)]

    axes[1].scatter(non_smk["age"], non_smk["charges"], s=14, alpha=0.45, color=SECONDARY, label="Non-Smoker")
    axes[1].scatter(smk_non_obese["age"], smk_non_obese["charges"], s=18, alpha=0.70, color="#F59E0B", label="Smoker (BMI < 30)")
    axes[1].scatter(smk_obese["age"], smk_obese["charges"], s=20, alpha=0.80, color=ACCENT, label="Smoker & Obese (BMI >= 30)")
    axes[1].set_title("Age vs. Medical Charges (Smoker x Obesity Effect)")
    axes[1].set_xlabel("Age (Years)")
    axes[1].set_ylabel("Annual Charges (USD)")
    axes[1].legend(frameon=True, fontsize=8.5)

    fig.savefig(os.path.join(out_dir, "01_eda_charges_distribution.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 2. Correlation Heatmap
    corr_df = pd.DataFrame(
        {
            "Age": df["age"],
            "BMI": df["bmi"],
            "Children": df["children"],
            "Prior Claims": df["claim_history"],
            "Smoker": (df["smoker"] == "yes").astype(int),
            "Diabetic": (df["diabetic"] == "yes").astype(int),
            "Hypertension": (df["blood_pressure"] == "hypertension").astype(int),
            "High Exercise": (df["exercise_frequency"] == "high").astype(int),
            "Charges": df["charges"],
        }
    )
    corr = corr_df.corr()
    fig, ax = plt.subplots(figsize=(7.2, 5.6), constrained_layout=True)
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        square=True,
        linewidths=0.6,
        cbar_kws={"shrink": 0.8},
        ax=ax,
        annot_kws={"size": 8.5},
    )
    ax.set_title("Feature Correlation Matrix with Medical Insurance Charges")
    fig.savefig(os.path.join(out_dir, "02_correlation_heatmap.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def generate_evaluation_plots(results: list[dict], best_name: str, y_test: np.ndarray, y_pred: np.ndarray, feature_names: list[str], importances: np.ndarray, out_dir: str):
    # 3. Model Comparison (R2 % and RMSE)
    df_res = pd.DataFrame(results).sort_values("test_r2", ascending=True)
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4), constrained_layout=True)

    colors = [ACCENT if n == best_name else SECONDARY for n in df_res["model"]]
    bars = axes[0].barh(df_res["model"], df_res["test_r2"] * 100.0, color=colors, height=0.58)
    axes[0].axvline(95.0, color="#DC2626", linestyle="--", linewidth=1.5, label="95% Target Threshold")
    axes[0].set_xlim(70, 102)
    axes[0].set_xlabel("Test R² Accuracy (%)")
    axes[0].set_title("Model Accuracy Comparison (Test R² %)")
    axes[0].legend(loc="lower right", frameon=True)
    for bar, val in zip(bars, df_res["test_r2"] * 100.0):
        axes[0].text(val + 0.4, bar.get_y() + bar.get_height() / 2, f"{val:.2f}%", va="center", fontsize=9, fontweight="bold")

    bars2 = axes[1].barh(df_res["model"], df_res["test_rmse"], color=colors, height=0.58)
    axes[1].set_xlabel("Test RMSE (USD — Lower is Better)")
    axes[1].set_title("Prediction Error Comparison (RMSE)")
    axes[1].set_xlim(0, df_res["test_rmse"].max() * 1.22)
    for bar, val in zip(bars2, df_res["test_rmse"]):
        axes[1].text(val + 120, bar.get_y() + bar.get_height() / 2, f"${val:,.0f}", va="center", fontsize=9)

    fig.savefig(os.path.join(out_dir, "03_model_comparison.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 4. Actual vs Predicted
    r2_val = r2_score(y_test, y_pred)
    rmse_val = root_mean_squared_error(y_test, y_pred)
    mae_val = mean_absolute_error(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(6.8, 5.2), constrained_layout=True)
    ax.scatter(y_test, y_pred, s=22, alpha=0.55, color=PRIMARY, edgecolors="white", linewidth=0.3, label="Test Predictions")
    lim_min = min(y_test.min(), y_pred.min()) * 0.95
    lim_max = max(y_test.max(), y_pred.max()) * 1.03
    ax.plot([lim_min, lim_max], [lim_min, lim_max], color=ACCENT, linestyle="--", linewidth=2, label="Perfect Prediction (y = x)")
    ax.set_xlim(lim_min, lim_max)
    ax.set_ylim(lim_min, lim_max)
    ax.set_xlabel("Actual Annual Charges (USD)")
    ax.set_ylabel("Predicted Annual Charges (USD)")
    ax.set_title(f"Actual vs. Predicted Charges ({best_name})")
    ax.legend(loc="upper left", frameon=True)
    ax.text(
        0.96,
        0.08,
        f"Test R² = {r2_val*100:.2f}%\nRMSE = ${rmse_val:,.2f}\nMAE  = ${mae_val:,.2f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=9.5,
        bbox=dict(boxstyle="round,pad=0.5", facecolor=BG_LIGHT, edgecolor=PRIMARY, linewidth=1.2),
    )
    fig.savefig(os.path.join(out_dir, "04_actual_vs_predicted.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 5. Residual Diagnostics
    residuals = y_test - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3), constrained_layout=True)
    axes[0].scatter(y_pred, residuals, s=18, alpha=0.55, color=SECONDARY)
    axes[0].axhline(0, color=ACCENT, linestyle="--", linewidth=1.6)
    axes[0].set_xlabel("Predicted Charges (USD)")
    axes[0].set_ylabel("Residual Error (Actual - Predicted)")
    axes[0].set_title("Residuals vs. Predicted Values")

    axes[1].hist(residuals, bins=30, color=PRIMARY, alpha=0.78, edgecolor="white")
    axes[1].axvline(0, color=ACCENT, linestyle="--", linewidth=1.6)
    axes[1].set_xlabel("Residual Error (USD)")
    axes[1].set_ylabel("Frequency")
    axes[1].set_title(f"Residual Error Distribution (Mean = ${residuals.mean():,.1f})")

    fig.savefig(os.path.join(out_dir, "05_residual_diagnostics.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 6. Top 10 Feature Importances
    idx = np.argsort(importances)[-10:]
    top_names = [feature_names[i].replace("_", " ").title() for i in idx]
    top_vals = importances[idx] * 100.0

    fig, ax = plt.subplots(figsize=(7.2, 4.6), constrained_layout=True)
    bars = ax.barh(top_names, top_vals, color=PRIMARY, height=0.62)
    ax.set_xlabel("Relative Feature Importance (%)")
    ax.set_title(f"Top 10 Cost Drivers ({best_name})")
    ax.set_xlim(0, top_vals.max() * 1.18)
    for bar, val in zip(bars, top_vals):
        ax.text(val + 0.5, bar.get_y() + bar.get_height() / 2, f"{val:.1f}%", va="center", fontsize=9)
    fig.savefig(os.path.join(out_dir, "06_feature_importance.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def main():
    t0 = time.time()
    data_path = os.path.join(PROJECT_ROOT, "data", "medical_insurance.csv")
    out_dir = os.path.join(PROJECT_ROOT, "outputs")
    models_dir = os.path.join(PROJECT_ROOT, "models")
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(models_dir, exist_ok=True)

    df = pd.read_csv(data_path)
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")

    # Step 1: Generate EDA plots
    generate_eda_plots(df, out_dir)
    print("Generated EDA visualizations.")

    # Step 2: Train/Test Split (80/20)
    X_df = df.drop(columns=["charges"])
    y = df["charges"].to_numpy(dtype=float)
    X_train_df, X_test_df, y_train, y_test = train_test_split(X_df, y, test_size=0.20, seed=42)

    # Baseline preprocessor (raw features only) for linear baselines
    prep_raw = InsurancePreprocessor(add_domain_features=False, scale_numeric=True)
    X_tr_raw = prep_raw.fit_transform(X_train_df)
    X_te_raw = prep_raw.transform(X_test_df)

    # Engineered preprocessor (adds non-linear domain interactions) for advanced models
    prep_eng = InsurancePreprocessor(add_domain_features=True, scale_numeric=True)
    X_tr_eng = prep_eng.fit_transform(X_train_df)
    X_te_eng = prep_eng.transform(X_test_df)

    model_specs = [
        ("Multiple Linear Regression", lambda: LinearRegressionModel(), False),
        ("Ridge Regression (L2)", lambda: RidgeRegressionModel(alpha=2.0), False),
        ("Decision Tree Regressor", lambda: DecisionTreeRegressorModel(max_depth=8, min_samples_split=10, min_samples_leaf=5, seed=42), True),
        ("Random Forest Regressor", lambda: RandomForestRegressorModel(n_estimators=45, max_depth=11, min_samples_split=6, min_samples_leaf=3, seed=42), True),
        ("Polynomial Ridge (Degree 2)", lambda: PolynomialRidgeModel(alpha=3.0), True),
        ("Gradient Boosting Regressor", lambda: GradientBoostingRegressorModel(n_estimators=140, learning_rate=0.08, max_depth=4, min_samples_split=10, min_samples_leaf=5, subsample=0.85, seed=42), True),
    ]

    results = []
    trained_models = {}

    print("\nTraining & evaluating 6 regression models...")
    print("-" * 88)
    print(f"{'Model':<32} | {'Train R2':>9} | {'Test R2':>9} | {'MAE ($)':>9} | {'RMSE ($)':>9} | {'MAPE':>7}")
    print("-" * 88)

    for name, factory, use_eng in model_specs:
        m = factory()
        Xtr = X_tr_eng if use_eng else X_tr_raw
        Xte = X_te_eng if use_eng else X_te_raw
        m.fit(Xtr, y_train)
        pred_tr = m.predict(Xtr)
        pred_te = m.predict(Xte)

        tr_r2 = r2_score(y_train, pred_tr)
        te_r2 = r2_score(y_test, pred_te)
        te_mae = mean_absolute_error(y_test, pred_te)
        te_rmse = root_mean_squared_error(y_test, pred_te)
        te_mape = mean_absolute_percentage_error(y_test, pred_te)

        results.append(
            {
                "model": name,
                "uses_engineered_features": use_eng,
                "train_r2": round(tr_r2, 5),
                "test_r2": round(te_r2, 5),
                "test_accuracy_pct": round(te_r2 * 100.0, 2),
                "test_mae": round(te_mae, 2),
                "test_rmse": round(te_rmse, 2),
                "test_mape_pct": round(te_mape, 2),
            }
        )
        trained_models[name] = (m, use_eng, pred_te)
        print(f"{name:<32} | {tr_r2*100:8.2f}% | {te_r2*100:8.2f}% | ${te_mae:8,.1f} | ${te_rmse:8,.1f} | {te_mape:6.2f}%")

    print("-" * 88)

    # Select best model by Test R2
    best_entry = max(results, key=lambda r: r["test_r2"])
    best_name = best_entry["model"]
    best_model, best_use_eng, best_pred_te = trained_models[best_name]

    # 5-Fold Cross-Validation on the best model
    print(f"\nRunning 5-Fold Cross-Validation on best model ({best_name})...")
    best_factory = [f for n, f, _ in model_specs if n == best_name][0]
    cv_stats = cross_validate_r2(best_factory, X_df, y, k=5, seed=42, add_domain_features=best_use_eng)
    print(f"5-Fold CV R²: {cv_stats['cv_r2_mean']*100:.2f}% (+/- {cv_stats['cv_r2_std']*100:.2f}%)")

    # Feature importances (use Gradient Boosting or Random Forest importances if best is Polynomial Ridge)
    if hasattr(best_model, "feature_importances_") and best_model.feature_importances_ is not None:
        imp_vec = best_model.feature_importances_
        imp_model_name = best_name
    else:
        gb_model = trained_models["Gradient Boosting Regressor"][0]
        imp_vec = gb_model.feature_importances_
        imp_model_name = "Gradient Boosting Regressor"

    # Generate evaluation plots
    generate_evaluation_plots(
        results=results,
        best_name=best_name,
        y_test=y_test,
        y_pred=best_pred_te,
        feature_names=prep_eng.feature_names_,
        importances=imp_vec,
        out_dir=out_dir,
    )
    print("Generated model evaluation & diagnostic plots.")

    # Refit final production pipeline on full training split (or full dataset? Keep train split or refit on full dataset — let's refit best pipeline on full dataset for deployment after verified CV, and record held-out test metrics transparently!)
    final_prep = InsurancePreprocessor(add_domain_features=best_use_eng, scale_numeric=True)
    final_model = best_factory()
    final_pipeline = InsurancePipeline(final_prep, final_model)
    final_pipeline.fit(X_df, y)

    model_path = os.path.join(models_dir, "best_insurance_model.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(
            {
                "pipeline": final_pipeline,
                "best_model_name": best_name,
                "metrics": best_entry,
                "cv_stats": cv_stats,
                "feature_columns": list(X_df.columns),
            },
            f,
        )
    print(f"Saved trained production pipeline to: {model_path}")

    # Save JSON metrics summary
    summary = {
        "dataset": {
            "rows": int(df.shape[0]),
            "features": int(df.shape[1] - 1),
            "train_rows": int(len(X_train_df)),
            "test_rows": int(len(X_test_df)),
            "target_mean_usd": round(float(y.mean()), 2),
            "target_median_usd": round(float(np.median(y)), 2),
            "target_min_usd": round(float(y.min()), 2),
            "target_max_usd": round(float(y.max()), 2),
        },
        "best_model": best_name,
        "best_metrics": best_entry,
        "cv_5fold": {
            "mean_r2": round(cv_stats["cv_r2_mean"], 5),
            "mean_r2_pct": round(cv_stats["cv_r2_mean"] * 100.0, 2),
            "std_r2_pct": round(cv_stats["cv_r2_std"] * 100.0, 2),
            "fold_r2_pct": [round(s * 100.0, 2) for s in cv_stats["fold_scores"]],
        },
        "all_models": results,
        "top_features": [
            {"feature": prep_eng.feature_names_[i], "importance_pct": round(float(imp_vec[i] * 100.0), 2)}
            for i in np.argsort(imp_vec)[::-1][:10]
        ],
        "importance_source_model": imp_model_name,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    metrics_path = os.path.join(out_dir, "model_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved metrics summary to: {metrics_path}")
    print(f"Total training & visualization time: {summary['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
