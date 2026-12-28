"""
Dataset acquisition, loading, and Exploratory Data Analysis (EDA) module.

Downloads the official UCI Student Performance (Portuguese) dataset,
loads it into Pandas, computes actual dataset statistics, generates
EDA visualizations, and writes dataset/dataset_information.txt.
"""

import io
import zipfile
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns

import config
from src.utils import ensure_dir, save_json


def _extract_student_por_from_zip(zip_bytes: bytes, dest_path: Path) -> bool:
    """Recursively search a zip archive (including nested zips) for student-por.csv."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        for name in zf.namelist():
            if name.endswith("student-por.csv"):
                ensure_dir(dest_path.parent)
                with zf.open(name) as src_file, open(dest_path, "wb") as dst_file:
                    dst_file.write(src_file.read())
                return True
            if name.endswith(".zip"):
                nested_bytes = zf.read(name)
                if _extract_student_por_from_zip(nested_bytes, dest_path):
                    return True
    return False


def download_uci_dataset(
    zip_url: str = config.UCI_ZIP_URL,
    dest_path: Path = config.DATASET_PATH,
    force: bool = False,
) -> Path:
    """
    Download the official UCI Student Performance dataset and extract student-por.csv.

    Raises RuntimeError with manual download instructions if the download fails.
    """
    if dest_path.exists() and not force:
        return dest_path

    try:
        response = requests.get(zip_url, timeout=30)
        response.raise_for_status()
        found = _extract_student_por_from_zip(response.content, dest_path)
        if not found:
            raise FileNotFoundError("student-por.csv was not found inside the UCI archive.")
        return dest_path
    except Exception as exc:
        manual_msg = (
            f"Failed to automatically download the UCI dataset from {zip_url}.\n"
            f"Error: {exc}\n\n"
            "Manual download procedure:\n"
            f"1. Visit {config.UCI_DATASET_URL}\n"
            "2. Click 'Download' to get 'student+performance.zip'.\n"
            "3. Extract 'student.zip' (if nested) and copy 'student-por.csv' into:\n"
            f"   {dest_path}\n"
        )
        raise RuntimeError(manual_msg) from exc


def load_raw_dataset(dataset_path: Path = config.DATASET_PATH) -> pd.DataFrame:
    """
    Load the UCI student-por.csv dataset.

    The official UCI file uses ';' as its delimiter.
    """
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {dataset_path}. Run download_uci_dataset() first."
        )

    df = pd.read_csv(dataset_path, sep=";")
    if df.shape[1] == 1:
        # Fallback in case a comma-separated copy is encountered
        df = pd.read_csv(dataset_path, sep=",")

    if config.TARGET_COLUMN not in df.columns:
        raise ValueError(
            f"Expected target column '{config.TARGET_COLUMN}' not found. "
            f"Columns present: {list(df.columns)}"
        )
    return df


def run_eda(
    df: pd.DataFrame,
    output_dir: Path = config.EDA_RESULTS_DIR,
    info_path: Path = config.DATASET_INFO_PATH,
) -> dict[str, Any]:
    """
    Perform comprehensive Exploratory Data Analysis on the loaded dataset.

    Generates required visualizations under results/exploratory_analysis/
    and writes dataset/dataset_information.txt using actual computed metrics.
    """
    ensure_dir(output_dir)
    sns.set_theme(style="whitegrid", palette="deep")

    n_rows, n_cols = df.shape
    columns = list(df.columns)
    dtypes_dict = {col: str(dtype) for col, dtype in df.dtypes.items()}
    missing_counts = df.isnull().sum()
    total_missing = int(missing_counts.sum())
    duplicate_count = int(df.duplicated().sum())

    # Separate feature types (excluding G1, G2, G3 for input feature inspection)
    excluded = set(config.EXCLUDED_FEATURES + [config.TARGET_COLUMN])
    input_columns = [c for c in columns if c not in excluded]
    numerical_inputs = df[input_columns].select_dtypes(include=[np.number]).columns.tolist()
    categorical_inputs = df[input_columns].select_dtypes(exclude=[np.number]).columns.tolist()

    g3_stats = df[config.TARGET_COLUMN].describe().to_dict()
    below_threshold_count = int((df[config.TARGET_COLUMN] < config.SUPPORT_THRESHOLD).sum())
    below_threshold_pct = float(below_threshold_count / n_rows * 100.0)

    # Correlations of numerical inputs (and G3) with G3
    all_num_cols = numerical_inputs + [config.TARGET_COLUMN]
    corr_matrix = df[all_num_cols].corr()
    g3_correlations = (
        corr_matrix[config.TARGET_COLUMN]
        .drop(labels=[config.TARGET_COLUMN])
        .sort_values(key=lambda s: s.abs(), ascending=False)
    )

    # 1. Target grade (G3) distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    sns.histplot(df[config.TARGET_COLUMN], bins=21, kde=True, ax=ax, color="#2563EB")
    ax.axvline(
        df[config.TARGET_COLUMN].mean(),
        color="#DC2626",
        linestyle="--",
        linewidth=1.5,
        label=f"Mean = {df[config.TARGET_COLUMN].mean():.2f}",
    )
    ax.axvline(
        config.SUPPORT_THRESHOLD,
        color="#D97706",
        linestyle=":",
        linewidth=1.8,
        label=f"Support Threshold = {config.SUPPORT_THRESHOLD:.0f}",
    )
    ax.set_title("Distribution of Final Grade (G3)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Final Grade (G3, 0-20)")
    ax.set_ylabel("Number of Students")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_dir / "g3_distribution.png", dpi=150)
    plt.close(fig)

    # 2. Study time distribution
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    study_labels = {1: "<2 hrs", 2: "2-5 hrs", 3: "5-10 hrs", 4: ">10 hrs"}
    study_counts = df["studytime"].value_counts().sort_index()
    axes[0].bar(
        [study_labels.get(k, str(k)) for k in study_counts.index],
        study_counts.values,
        color="#3B82F6",
    )
    axes[0].set_title("Weekly Study Time Distribution", fontweight="bold")
    axes[0].set_xlabel("Study Time Category")
    axes[0].set_ylabel("Student Count")

    sns.boxplot(x="studytime", y=config.TARGET_COLUMN, data=df, ax=axes[1], color="#93C5FD")
    axes[1].set_xticklabels([study_labels.get(int(t.get_text()), t.get_text()) for t in axes[1].get_xticklabels()])
    axes[1].set_title("Final Grade (G3) by Study Time", fontweight="bold")
    axes[1].set_xlabel("Study Time Category")
    axes[1].set_ylabel("Final Grade (G3)")
    plt.tight_layout()
    plt.savefig(output_dir / "studytime_distribution.png", dpi=150)
    plt.close(fig)

    # 3. Absences distribution
    fig, ax = plt.subplots(figsize=(8, 4.8))
    sns.histplot(df["absences"], bins=25, kde=False, ax=ax, color="#0D9488")
    ax.set_title("Distribution of School Absences", fontsize=13, fontweight="bold")
    ax.set_xlabel("Number of Absences")
    ax.set_ylabel("Number of Students")
    plt.tight_layout()
    plt.savefig(output_dir / "absences_distribution.png", dpi=150)
    plt.close(fig)

    # 4. Age distribution
    fig, ax = plt.subplots(figsize=(8, 4.8))
    age_counts = df["age"].value_counts().sort_index()
    ax.bar(age_counts.index.astype(str), age_counts.values, color="#6366F1")
    ax.set_title("Distribution of Student Age", fontsize=13, fontweight="bold")
    ax.set_xlabel("Age (years)")
    ax.set_ylabel("Number of Students")
    plt.tight_layout()
    plt.savefig(output_dir / "age_distribution.png", dpi=150)
    plt.close(fig)

    # 5. Correlation heatmap (numerical inputs + G3)
    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(
        corr_matrix,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Correlation Heatmap (Numerical Input Features & G3)", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(output_dir / "correlation_heatmap.png", dpi=150)
    plt.close(fig)

    # 6. Relevant categorical feature distributions
    cat_to_plot = ["school", "sex", "address", "higher", "internet", "schoolsup"]
    cat_to_plot = [c for c in cat_to_plot if c in df.columns]
    fig, axes = plt.subplots(2, 3, figsize=(13, 8))
    axes_flat = axes.flatten()
    for idx, col in enumerate(cat_to_plot):
        counts = df[col].value_counts()
        axes_flat[idx].bar(counts.index.astype(str), counts.values, color="#475569")
        axes_flat[idx].set_title(f"Distribution: {col}", fontweight="bold")
        axes_flat[idx].set_ylabel("Count")
    for idx in range(len(cat_to_plot), len(axes_flat)):
        axes_flat[idx].axis("off")
    plt.suptitle("Selected Categorical Feature Distributions", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    plt.savefig(output_dir / "categorical_distributions.png", dpi=150, bbox_inches="tight")
    plt.close(fig)

    # Build summary dictionary
    eda_summary: dict[str, Any] = {
        "n_rows": int(n_rows),
        "n_cols": int(n_cols),
        "columns": columns,
        "dtypes": dtypes_dict,
        "total_missing_values": total_missing,
        "duplicate_rows": duplicate_count,
        "target_column": config.TARGET_COLUMN,
        "excluded_features": config.EXCLUDED_FEATURES,
        "input_feature_count": len(input_columns),
        "input_features": input_columns,
        "numerical_input_features": numerical_inputs,
        "categorical_input_features": categorical_inputs,
        "g3_stats": {k: float(v) for k, v in g3_stats.items()},
        "below_support_threshold_count": below_threshold_count,
        "below_support_threshold_pct": round(below_threshold_pct, 2),
        "top_g3_correlations": {k: round(float(v), 4) for k, v in g3_correlations.items()},
    }

    save_json(eda_summary, output_dir / "eda_summary.json")

    # Write dataset/dataset_information.txt dynamically from actual data
    info_lines = [
        "====================================================================",
        "DATASET INFORMATION — STUDENT ACADEMIC PERFORMANCE CALCULATOR",
        "====================================================================",
        "",
        "1. DATASET ORIGIN & SOURCE",
        "--------------------------",
        "Dataset Name   : Student Performance Dataset (Portuguese Language Course)",
        "Original File  : student-por.csv",
        "Repository     : UCI Machine Learning Repository",
        f"Official URL   : {config.UCI_DATASET_URL}",
        "Authors        : Paulo Cortez and Alice Silva (2008), University of Minho, Portugal",
        "",
        "2. DIMENSIONS & INTEGRITY (COMPUTED FROM LOADED FILE)",
        "-----------------------------------------------------",
        f"Total Records  : {n_rows}",
        f"Total Columns  : {n_cols}",
        f"Missing Values : {total_missing}",
        f"Duplicate Rows : {duplicate_count}",
        "",
        "3. TARGET & FEATURE SELECTION",
        "-----------------------------",
        f"Target Variable      : {config.TARGET_COLUMN} (Final Period Grade, scale 0 to 20)",
        f"Excluded Variables   : {', '.join(config.EXCLUDED_FEATURES)} (First- and second-period grades excluded to ensure early prediction without prior exam leakage)",
        f"Input Features Used  : {len(input_columns)} ({len(numerical_inputs)} numerical, {len(categorical_inputs)} categorical)",
        f"Numerical Inputs     : {', '.join(numerical_inputs)}",
        f"Categorical Inputs   : {', '.join(categorical_inputs)}",
        "",
        "4. TARGET VARIABLE (G3) SUMMARY STATISTICS",
        "------------------------------------------",
        f"Mean    : {g3_stats['mean']:.4f}",
        f"Std Dev : {g3_stats['std']:.4f}",
        f"Min     : {g3_stats['min']:.4f}",
        f"25%     : {g3_stats['25%']:.4f}",
        f"Median  : {g3_stats['50%']:.4f}",
        f"75%     : {g3_stats['75%']:.4f}",
        f"Max     : {g3_stats['max']:.4f}",
        f"Students with G3 < {config.SUPPORT_THRESHOLD:.0f} : {below_threshold_count} ({below_threshold_pct:.2f}%)",
        "",
        "5. TOP NUMERICAL CORRELATIONS WITH G3",
        "-------------------------------------",
    ]
    for feat, corr_val in g3_correlations.items():
        info_lines.append(f"  {feat:<12s}: {corr_val:+.4f}")

    info_lines.extend([
        "",
        "6. MEANING OF IMPORTANT ATTRIBUTES",
        "----------------------------------",
        "  school     : Student's school ('GP' Gabriel Pereira or 'MS' Mousinho da Silveira)",
        "  sex        : Student's sex ('F' female or 'M' male)",
        "  age        : Student's age (numeric, 15 to 22)",
        "  address    : Home address type ('U' urban or 'R' rural)",
        "  Medu/Fedu  : Mother's / Father's education (0 none to 4 higher education)",
        "  studytime  : Weekly study time (1: <2h, 2: 2-5h, 3: 5-10h, 4: >10h)",
        "  failures   : Number of past class failures (n if 1<=n<3, else 4)",
        "  schoolsup  : Extra educational support ('yes' or 'no')",
        "  famsup     : Family educational support ('yes' or 'no')",
        "  higher     : Wants to take higher education ('yes' or 'no')",
        "  internet   : Internet access at home ('yes' or 'no')",
        "  Dalc/Walc  : Workday / Weekend alcohol consumption (1 very low to 5 very high)",
        "  health     : Current health status (1 very bad to 5 very good)",
        "  absences   : Number of school absences (numeric, 0 to 93)",
        "  G3         : Final grade (numeric, 0 to 20) — Regression Target",
        "",
        "7. SUITABILITY & LIMITATIONS",
        "----------------------------",
        "Suitability: Rich mix of demographic, family, study, and attendance attributes",
        "for early academic performance estimation without relying on prior grades (G1/G2).",
        "Limitations: Relatively small sample size from two Portuguese secondary schools",
        "(2005-2006); cultural and institutional context may not generalize directly to",
        "other universities; excluding G1/G2 increases prediction uncertainty because",
        "mid-term academic performance is not available at the early prediction point.",
    ])

    ensure_dir(info_path.parent)
    info_path.write_text("\n".join(info_lines), encoding="utf-8")

    return eda_summary


if __name__ == "__main__":
    path = download_uci_dataset()
    dataframe = load_raw_dataset(path)
    summary = run_eda(dataframe)
    print(f"Dataset loaded from: {path}")
    print(f"Shape: {summary['n_rows']} rows x {summary['n_cols']} columns")
    print(f"Missing values: {summary['total_missing_values']}, Duplicates: {summary['duplicate_rows']}")
    print(f"Input features ({summary['input_feature_count']}): {summary['input_features']}")
    print(f"EDA plots and summary saved to: {config.EDA_RESULTS_DIR}")
