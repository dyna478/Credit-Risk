"""
Utility functions for credit risk EDA and feature analysis.

These are extracted from the original notebook so they can be reused
in other notebooks or scripts.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.stats import chi2_contingency


def analyze_distributions(df: pd.DataFrame, output_path: str = "distributions_report.png"):
    """
    Analyze and plot distributions for all columns in a DataFrame.

    Parameters
    ----------
    df : pandas.DataFrame
        The data to analyze.
    output_path : str, optional
        Path to save the combined plot (default: 'distributions_report.png').

    Returns
    -------
    matplotlib.figure.Figure
        The figure containing all distribution plots.
    """
    numerical_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

    print("=" * 60)
    print("DISTRIBUTION ANALYSIS")
    print("=" * 60)

    # Analyze numerical columns
    if numerical_cols:
        print(f"\nNUMERICAL COLUMNS ({len(numerical_cols)})")
        print("-" * 60)

        for col in numerical_cols:
            print(f"\n{col}:")
            print(f"  Count:    {df[col].count()}")
            print(f"  Mean:     {df[col].mean():.2f}")
            print(f"  Median:   {df[col].median():.2f}")
            print(f"  Std Dev:  {df[col].std():.2f}")
            print(f"  Min:      {df[col].min():.2f}")
            print(f"  Max:      {df[col].max():.2f}")
            print(f"  Missing:  {df[col].isna().sum()} ({df[col].isna().sum() / len(df) * 100:.1f}%)")

            if df[col].count() > 0:
                print(f"  Skewness: {df[col].skew():.2f}")
                print(f"  Kurtosis: {df[col].kurtosis():.2f}")

    # Analyze categorical columns
    if categorical_cols:
        print(f"\nCATEGORICAL COLUMNS ({len(categorical_cols)})")
        print("-" * 60)

        for col in categorical_cols:
            print(f"\n{col}:")
            print(f"  Unique values: {df[col].nunique()}")
            print(f"  Missing:       {df[col].isna().sum()} ({df[col].isna().sum() / len(df) * 100:.1f}%)")
            print("  Top 5 values:")
            top_values = df[col].value_counts().head(5)
            for val, count in top_values.items():
                print(f"    {val}: {count} ({count / len(df) * 100:.1f}%)")

    total_cols = len(numerical_cols) + len(categorical_cols)
    if total_cols == 0:
        print("\nNo columns to plot.")
        return None

    ncols = min(3, total_cols)
    nrows = (total_cols + ncols - 1) // ncols

    fig = plt.figure(figsize=(6 * ncols, 5 * nrows))
    plot_idx = 1

    # Plot numerical columns
    for col in numerical_cols:
        ax = plt.subplot(nrows, ncols, plot_idx)
        data = df[col].dropna()

        if len(data) > 0:
            ax.hist(data, bins=30, alpha=0.7, color="skyblue", edgecolor="black")
            ax2 = ax.twinx()
            data.plot(kind="kde", ax=ax2, color="red", linewidth=2)
            ax2.set_ylabel("Density", color="red")
            ax2.tick_params(axis="y", labelcolor="red")

            ax.set_xlabel(col)
            ax.set_ylabel("Frequency")
            ax.set_title(f"{col}\n(Mean: {data.mean():.2f}, Std: {data.std():.2f})")
            ax.grid(alpha=0.3)

        plot_idx += 1

    # Plot categorical columns
    for col in categorical_cols:
        ax = plt.subplot(nrows, ncols, plot_idx)
        value_counts = df[col].value_counts().head(10)

        if len(value_counts) > 0:
            value_counts.plot(kind="bar", ax=ax, color="lightcoral", edgecolor="black")
            ax.set_xlabel(col)
            ax.set_ylabel("Count")
            ax.set_title(f"{col}\n({df[col].nunique()} unique values)")
            ax.tick_params(axis="x", rotation=45)
            ax.grid(alpha=0.3, axis="y")

        plot_idx += 1

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"\nPlots saved to: {output_path}")
    plt.show()

    return fig


def analyze_correlation(
    df: pd.DataFrame,
    target_col: str | None = None,
    threshold: float = 0.8,
    output_path: str = "correlation_analysis.png",
):
    """
    Analyze correlation matrix with focus on credit risk modeling.

    Parameters
    ----------
    df : pandas.DataFrame
        Data to analyze.
    target_col : str, optional
        Target variable name.
    threshold : float, optional
        Threshold for high correlation between features.
    output_path : str, optional
        Path to save the correlation plot.

    Returns
    -------
    dict
        Dictionary containing correlation matrices and recommendations.
    """
    numerical_df = df.select_dtypes(include=[np.number])

    if numerical_df.empty:
        print("No numerical columns found for correlation analysis.")
        return None

    corr_matrix = numerical_df.corr()

    print("=" * 70)
    print("CORRELATION ANALYSIS FOR CREDIT RISK MODEL")
    print("=" * 70)

    # High correlations
    print("\nHIGH CORRELATIONS (Multicollinearity Detection)")
    print("-" * 70)

    high_corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i + 1, len(corr_matrix.columns)):
            if abs(corr_matrix.iloc[i, j]) >= threshold:
                col1 = corr_matrix.columns[i]
                col2 = corr_matrix.columns[j]
                corr_val = corr_matrix.iloc[i, j]
                high_corr_pairs.append(
                    {"Feature_1": col1, "Feature_2": col2, "Correlation": round(corr_val, 3)}
                )
                print(f"  {col1} <-> {col2}: {corr_val:.3f}")

    if not high_corr_pairs:
        print(f"  No feature pairs with correlation >= {threshold}")

    # Correlation with target
    target_corr = None
    if target_col and target_col in corr_matrix.columns:
        print(f"\nCORRELATION WITH TARGET: '{target_col}'")
        print("-" * 70)

        target_corr = corr_matrix[target_col].drop(target_col).sort_values(ascending=False)

        print("\nTop Positive Correlations:")
        for feat, corr in target_corr.head(5).items():
            print(f"  {feat}: {corr:.3f}")

        print("\nTop Negative Correlations:")
        for feat, corr in target_corr.tail(5).items():
            print(f"  {feat}: {corr:.3f}")

    # Recommendations (simplified)
    recommendations: list[str] = []
    if high_corr_pairs:
        recommendations.append("Handle multicollinearity (drop, regularize, or use PCA).")

    if target_col and target_corr is not None:
        weak_features = target_corr[abs(target_corr) < 0.05]
        if len(weak_features) > 0:
            recommendations.append("Consider removing or engineering weak predictors.")

    print("\nGENERAL CREDIT RISK MODEL BEST PRACTICES:")
    print("  • Check for class imbalance in target variable.")
    print("  • Use SMOTE or class weights if imbalanced.")
    print("  • Consider non-linear models (tree-based, ensembles).")
    print("  • Use stratified cross-validation.")
    print("  • Track AUC-ROC, Precision, Recall, F1.")

    # Visualizations
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    sns.heatmap(
        corr_matrix,
        annot=False,
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        square=True,
        ax=axes[0],
        cbar_kws={"label": "Correlation"},
    )
    axes[0].set_title("Full Correlation Matrix", fontsize=14, fontweight="bold")

    if target_col and target_corr is not None:
        top_n = 15
        target_corr_top = pd.concat(
            [target_corr.head(top_n // 2), target_corr.tail(top_n // 2)]
        ).sort_values()

        colors = ["red" if x < 0 else "green" for x in target_corr_top.values]
        target_corr_top.plot(kind="barh", ax=axes[1], color=colors, edgecolor="black")
        axes[1].set_xlabel("Correlation Coefficient", fontsize=12)
        axes[1].set_title(
            f"Top Features Correlated with {target_col}", fontsize=14, fontweight="bold"
        )
        axes[1].axvline(x=0, color="black", linestyle="-", linewidth=0.8)
        axes[1].grid(alpha=0.3, axis="x")
    else:
        corr_values = corr_matrix.values[np.triu_indices_from(corr_matrix.values, k=1)]
        axes[1].hist(
            corr_values, bins=30, color="steelblue", edgecolor="black", alpha=0.7
        )
        axes[1].set_xlabel("Correlation Coefficient", fontsize=12)
        axes[1].set_ylabel("Frequency", fontsize=12)
        axes[1].set_title("Distribution of Correlations", fontsize=14, fontweight="bold")
        axes[1].axvline(x=0, color="red", linestyle="--", linewidth=2)
        axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"\nCorrelation plots saved to: {output_path}")
    plt.show()

    return {
        "correlation_matrix": corr_matrix,
        "high_correlations": pd.DataFrame(high_corr_pairs) if high_corr_pairs else None,
        "target_correlations": target_corr,
        "recommendations": recommendations,
    }


def remove_correlated_features(
    df: pd.DataFrame,
    threshold: float = 0.8,
    target_col: str | None = None,
):
    """
    Remove one feature from each highly correlated pair.

    Parameters
    ----------
    df : pandas.DataFrame
        Input data.
    threshold : float, optional
        Correlation threshold.
    target_col : str, optional
        Target column name to prioritize which feature to keep.

    Returns
    -------
    (pandas.DataFrame, list[str])
        Reduced DataFrame and list of removed feature names.
    """
    numerical_df = df.select_dtypes(include=[np.number])
    corr_matrix = numerical_df.corr().abs()

    upper_tri = corr_matrix.where(
        np.triu(np.ones(corr_matrix.shape), k=1).astype(bool)
    )

    to_drop: set[str] = set()

    for column in upper_tri.columns:
        correlated_features = upper_tri[column][upper_tri[column] >= threshold].index.tolist()

        for feat in correlated_features:
            if feat not in to_drop and column not in to_drop:
                if target_col and target_col in corr_matrix.columns:
                    target_corr = corr_matrix[target_col]
                    if abs(target_corr[column]) >= abs(target_corr[feat]):
                        to_drop.add(feat)
                    else:
                        to_drop.add(column)
                else:
                    to_drop.add(feat)

    to_drop_list = list(to_drop)
    print(f"\nRemoving {len(to_drop_list)} correlated features:")
    for feat in to_drop_list:
        print(f"  • {feat}")

    return df.drop(columns=to_drop_list), to_drop_list


def cramers_v(x: pd.Series, y: pd.Series) -> float:
    """
    Compute Cramér's V statistic for categorical-categorical association.

    Parameters
    ----------
    x, y : pandas.Series
        Categorical variables.

    Returns
    -------
    float
        Cramér's V value between 0 and 1.
    """
    contingency = pd.crosstab(x, y)
    chi2, _, _, _ = chi2_contingency(contingency)
    n = contingency.sum().sum()
    k = min(contingency.shape) - 1
    if n == 0 or k == 0:
        return 0.0
    return float(np.sqrt(chi2 / (n * k)))


