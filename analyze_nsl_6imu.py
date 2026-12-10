import glob
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

DATASET_DIR = Path("dataset")
LABELS = ["aap", "khanchhu"]


def load_samples(dataset_dir: Path, labels: list[str]) -> tuple[pd.DataFrame, list[str]]:
    rows = []
    feature_names: list[str] | None = None

    for label in labels:
        files = sorted(glob.glob(str(dataset_dir / label / "**" / "*.csv"), recursive=True))
        if not files:
            print(f"[WARN] No CSV files found for label '{label}' under {dataset_dir / label}")
            continue

        for fp in files:
            df_raw = pd.read_csv(fp)
            # Keep only numeric columns (ignores non-numeric timestamp/status columns if present)
            num_df = df_raw.select_dtypes(include=[np.number]).copy()
            # Drop unnamed index columns if present
            num_df = num_df.loc[:, ~num_df.columns.str.contains("^Unnamed", case=False)]

            if num_df.empty:
                print(f"[WARN] Skipping {fp}: no numeric sensor columns.")
                continue

            nan_count = int(num_df.isna().sum().sum())
            if nan_count > 0:
                print(f"[INFO] {Path(fp).name} ({label}): {nan_count} NaN values; interpolating/filling.")
                num_df = num_df.interpolate(limit_direction="both").fillna(0.0)

            arr = num_df.to_numpy(dtype=np.float64)
            cols = list(num_df.columns)

            # Extract compact time-series statistics per channel
            means = np.mean(arr, axis=0)
            stds = np.std(arr, axis=0, ddof=1) if arr.shape[0] > 1 else np.zeros_like(means)
            mins = np.min(arr, axis=0)
            maxs = np.max(arr, axis=0)
            ptps = maxs - mins
            rms = np.sqrt(np.mean(arr**2, axis=0))

            feats = np.concatenate([means, stds, mins, maxs, ptps, rms])
            names = (
                [f"{c}__mean" for c in cols]
                + [f"{c}__std" for c in cols]
                + [f"{c}__min" for c in cols]
                + [f"{c}__max" for c in cols]
                + [f"{c}__ptp" for c in cols]
                + [f"{c}__rms" for c in cols]
            )

            if feature_names is None:
                feature_names = names
            elif names != feature_names:
                raise ValueError(f"Column mismatch in {fp}: expected {len(feature_names)} features, got {len(names)}")

            rec = {
                "label": label,
                "file": str(fp),
                "frames": arr.shape[0],
                "nan_count": nan_count,
            }
            for k, v in zip(feature_names, feats):
                rec[k] = float(v)
            rows.append(rec)

    if not rows or feature_names is None:
        raise RuntimeError("No valid sample CSVs loaded.")
    return pd.DataFrame(rows), feature_names


def holm_bonferroni(pvals: np.ndarray) -> np.ndarray:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = (m - rank) * pvals[idx]
        running_max = max(running_max, val)
        adj[idx] = min(1.0, running_max)
    return adj


def main() -> None:
    df, feature_names = load_samples(DATASET_DIR, LABELS)
    print(f"\nLoaded {len(df)} samples across classes: {df['label'].value_counts().to_dict()}")
    print(f"Frame counts per sample: min={df['frames'].min()}, median={df['frames'].median()}, max={df['frames'].max()}")
    print(f"Total engineered summary features: {len(feature_names)} ({len(feature_names)//6} numeric channels x 6 stats)")

    aap_df = df[df["label"] == "aap"]
    khan_df = df[df["label"] == "khanchhu"]

    # 1. Non-parametric difference test per feature (Mann-Whitney U)
    stats_rows = []
    raw_p = []
    for col in feature_names:
        x = aap_df[col].to_numpy()
        y = khan_df[col].to_numpy()
        u_stat, p_val = mannwhitneyu(x, y, alternative="two-sided")
        # Rank-biserial correlation effect size r in [-1, 1]
        n1, n2 = len(x), len(y)
        r_rb = 1.0 - (2.0 * u_stat) / (n1 * n2)
        raw_p.append(p_val)
        stats_rows.append({
            "feature": col,
            "aap_median": float(np.median(x)),
            "aap_iqr": float(np.subtract(*np.percentile(x, [75, 25]))),
            "khanchhu_median": float(np.median(y)),
            "khanchhu_iqr": float(np.subtract(*np.percentile(y, [75, 25]))),
            "median_diff": float(np.median(y) - np.median(x)),
            "abs_rank_biserial": float(abs(r_rb)),
            "p_value": float(p_val),
        })

    stats_df = pd.DataFrame(stats_rows)
    stats_df["p_adj_holm"] = holm_bonferroni(np.array(raw_p))
    stats_df = stats_df.sort_values(["p_adj_holm", "abs_rank_biserial"], ascending=[True, False])

    print("\n=== TOP MOST DIFFERENT FEATURES ('aap' vs 'khanchhu') ===")
    print(
        stats_df.head(15).to_string(
            index=False,
            formatters={
                "aap_median": "{:.3f}".format,
                "aap_iqr": "{:.3f}".format,
                "khanchhu_median": "{:.3f}".format,
                "khanchhu_iqr": "{:.3f}".format,
                "median_diff": "{:+.3f}".format,
                "abs_rank_biserial": "{:.3f}".format,
                "p_value": "{:.2e}".format,
                "p_adj_holm": "{:.2e}".format,
            },
        )
    )

    # 2. Within-class spread vs Between-class distance in standardized feature space
    X = df[feature_names].to_numpy()
    y_bin = (df["label"] == "khanchhu").to_numpy().astype(int)

    scaler = StandardScaler()
    X_std = scaler.fit_transform(X)

    z_aap = X_std[y_bin == 0]
    z_khan = X_std[y_bin == 1]

    intra_aap = np.mean(np.linalg.norm(z_aap - np.mean(z_aap, axis=0), axis=1))
    intra_khan = np.mean(np.linalg.norm(z_khan - np.mean(z_khan, axis=0), axis=1))
    inter_centroid = np.linalg.norm(np.mean(z_khan, axis=0) - np.mean(z_aap, axis=0))

    print("\n=== GEOMETRY IN STANDARDIZED FEATURE SPACE ===")
    print(f"Mean distance to centroid ('aap'):      {intra_aap:.2f}")
    print(f"Mean distance to centroid ('khanchhu'): {intra_khan:.2f}")
    print(f"Distance between class centroids:       {inter_centroid:.2f}")

    # 3. PCA variance & top loadings
    pca = PCA(n_components=min(5, X_std.shape[1], X_std.shape[0]))
    Z_pca = pca.fit_transform(X_std)
    print("\n=== PCA EXPLAINED VARIANCE RATIO ===")
    for i, evr in enumerate(pca.explained_variance_ratio_, start=1):
        print(f"  PC{i}: {evr * 100:.1f}%")

    pc1_loadings = pd.Series(pca.components_[0], index=feature_names).abs().sort_values(ascending=False)
    print("  Top PC1 contributors:", ", ".join(f"{k} ({v:.2f})" for k, v in pc1_loadings.head(5).items()))

    # 4. Cross-validated separability check (5-fold Stratified CV)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    lr_scores = cross_val_score(LogisticRegression(max_iter=1000), X_std, y_bin, cv=cv, scoring="accuracy")
    rf_scores = cross_val_score(
        RandomForestClassifier(n_estimators=200, random_state=42), X, y_bin, cv=cv, scoring="accuracy"
    )

    print("\n=== 5-FOLD STRATIFIED CV ACCURACY (20 vs 20 samples) ===")
    print(f"  Logistic Regression (scaled): {lr_scores.mean()*100:.1f}% +/- {lr_scores.std()*100:.1f}%")
    print(f"  Random Forest (raw stats):    {rf_scores.mean()*100:.1f}% +/- {rf_scores.std()*100:.1f}%")

    # Save ranked table for quick inspection
    out_csv = Path("nsl_pattern_comparison.csv")
    stats_df.to_csv(out_csv, index=False)
    print(f"\nSaved full feature comparison to {out_csv.resolve()}")


if __name__ == "__main__":
    main()