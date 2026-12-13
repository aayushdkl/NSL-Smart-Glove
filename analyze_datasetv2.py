#!/usr/bin/env python3
"""
NSL glove dataset analyzer (works with 2+ people and scales automatically).

Expected layout:  dataset/<label>/<person>/<ID>_sample_NNN.csv   (150 x 13 each)

Run from the folder that contains dataset/:
    python3 analyze_dataset.py
    python3 analyze_dataset.py --drop-flagged     # exclude QC-flagged files

Needs: numpy pandas scikit-learn matplotlib
"""
import os
import glob
import argparse
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             confusion_matrix, f1_score)
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore", category=UserWarning)

EXPECTED_FRAMES = 150
OUT_DIR = "analysis_out"
COLS = ["pinky", "ring", "middle", "index", "thumb",
        "pitch", "roll", "wax", "way", "waz", "wgx", "wgy", "wgz"]


# =========================================================
# 1. Loading + quality control (tuned for glove-fw-2: +/-8g, +/-2000 dps)
# =========================================================
def qc_flags(X):
    """Return a list of reasons this recording looks broken (empty = healthy)."""
    flags = []
    if X.shape != (EXPECTED_FRAMES, len(COLS)):
        flags.append(f"bad_shape{X.shape}")
        return flags
    if not np.isfinite(X).all():
        flags.append("nan")
        return flags
    if np.abs(np.diff(X[:, :5], axis=0)).max() > 35:      # >35% finger jump in 20 ms
        flags.append("finger_jump>35%/frame")
    if np.abs(np.diff(X[:, 6])).max() > 180:              # roll wrapped through +/-180
        flags.append("roll_wrap")
    if np.abs(X[:, 10:13]).max() >= 1950:                 # +/-2000 dps gyro saturation
        flags.append("gyro_saturated")
    amag = np.linalg.norm(X[:, 7:10], axis=1)
    med_a = np.median(amag)
    if med_a < 0.75 or med_a > 1.40:                      # gravity sanity check
        flags.append(f"bad_wrist_|a|={med_a:.2f}g")
    if np.all(X[:, :5].std(axis=0) < 1e-4) and np.all(X[:, 5:7].std(axis=0) < 1e-4):
        flags.append("frozen_stream")
    return flags


def load_all(root):
    recs = []
    for path in sorted(glob.glob(os.path.join(root, "*", "*", "*.csv"))):
        parts = path.split(os.sep)
        label, person = parts[-3], parts[-2]
        try:
            df = pd.read_csv(path)
            X = df[COLS].to_numpy(dtype=float)
        except Exception as e:
            print(f"  [SKIP] {path}: {e}")
            continue
        recs.append({
            "path": path, "label": label, "person": person,
            "X": X, "flags": qc_flags(X),
        })
    return recs


# =========================================================
# 2. Features (one rich vector per 3s recording)
# =========================================================
def extract_features(X):
    fing = X[:, :5]
    pitch = X[:, 5:6]
    roll_rad = np.deg2rad(X[:, 6])
    # sin/cos avoids artificial +/-180 deg discontinuity
    pose = np.hstack([
        fing, pitch, np.sin(roll_rad)[:, None], np.cos(roll_rad)[:, None], X[:, 7:10]
    ])
    gyr = X[:, 10:13]

    f = [
        pose.mean(0),
        pose.std(0),
        pose.min(0),
        pose.max(0),
        np.percentile(pose, 90, axis=0) - np.percentile(pose, 10, axis=0),  # robust range
        pose[:20].mean(0),                                                  # start baseline
        pose[-30:].mean(0),                                                 # final hold (0.6s)
        np.concatenate([s.mean(0) for s in np.array_split(pose[:, :8], 5)]),# 5-segment shape
        np.abs(gyr).mean(0),
        np.abs(gyr).max(0),
        gyr.std(0),
        np.abs(np.diff(fing, axis=0)).sum(0),                               # per-finger path length
    ]
    return np.nan_to_num(np.concatenate([np.ravel(a) for a in f]))


def person_normalize(X, groups):
    """Z-score features within each person (tests if gap is just constant person offset)."""
    Xn = np.empty_like(X, dtype=float)
    for p in set(groups):
        m = groups == p
        mu = X[m].mean(axis=0)
        sd = X[m].std(axis=0)
        sd[sd < 1e-6] = 1.0
        Xn[m] = (X[m] - mu) / sd
    return Xn


# =========================================================
# 3. Models & evaluation helpers
# =========================================================
def make_models():
    return {
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)),
        "RBF-SVM": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=3.0, gamma="scale")),
        "RandForest": RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1),
        "Majority(dummy)": DummyClassifier(strategy="most_frequent"),
    }


def stratified_cv(model, X, y, seed=0):
    counts = np.bincount(pd.factorize(y)[0])
    k = min(5, int(counts.min()))
    if k < 2:
        return None
    pred = np.empty(len(y), dtype=object)
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(X, y):
        pred[te] = clone(model).fit(X[tr], y[tr]).predict(X[te])
    return pred


def lopo(model, X, y, groups):
    """Train on other person(s), test on held-out person."""
    pred = np.empty(len(y), dtype=object)
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        pred[te] = clone(model).fit(X[tr], y[tr]).predict(X[te])
    return pred


def permutation_test(model, X, y, groups, n_perm=40, seed=0):
    rng = np.random.default_rng(seed)
    scores = []
    for _ in range(n_perm):
        yp = y.copy()
        for p in set(groups):
            idx = np.where(groups == p)[0]
            yp[idx] = rng.permutation(y[idx])
        scores.append(f1_score(yp, lopo(model, X, yp, groups), average="macro"))
    return np.array(scores)


def sample_count_curve(model, X, y, groups, repeats=5, seed=0):
    """How cross-person accuracy improves as we use 1, 2, 4, ... samples per sign."""
    rng = np.random.default_rng(seed)
    people = sorted(set(groups))
    classes = sorted(set(y))
    min_per_cell = min(np.sum((groups == p) & (y == c)) for p in people for c in classes)
    if min_per_cell < 2:
        return [], np.array([]), np.array([])

    ns = sorted(set([1, 2, 3, 5, 8, 12, 16, min_per_cell]))
    ns = [n for n in ns if n <= min_per_cell]
    means, stds = [], []
    for n in ns:
        vals = []
        n_rep = 1 if n == min_per_cell else repeats
        for _ in range(n_rep):
            for held in people:
                te = groups == held
                tr_idx = []
                for p in people:
                    if p == held:
                        continue
                    for c in classes:
                        idx = np.where((groups == p) & (y == c))[0]
                        tr_idx.extend(rng.choice(idx, size=n, replace=False))
                tr_idx = np.array(tr_idx)
                pred = clone(model).fit(X[tr_idx], y[tr_idx]).predict(X[te])
                vals.append(f1_score(y[te], pred, average="macro"))
        means.append(np.mean(vals))
        stds.append(np.std(vals))
    return ns, np.array(means), np.array(stds)


def people_curve(model, X, y, groups, repeats=6, seed=0):
    """Runs automatically once you have 3+ people."""
    rng = np.random.default_rng(seed)
    people = sorted(set(groups))
    per_k = {}
    for held in people:
        others = [p for p in people if p != held]
        te = groups == held
        for k in range(1, len(others) + 1):
            vals = []
            for _ in range(1 if k == len(others) else repeats):
                chosen = rng.choice(others, size=k, replace=False)
                tr = np.isin(groups, chosen)
                if len(set(y[tr])) < 2:
                    continue
                pred = clone(model).fit(X[tr], y[tr]).predict(X[te])
                vals.append(balanced_accuracy_score(y[te], pred))
            if vals:
                per_k.setdefault(k, {}).setdefault(held, []).append(np.mean(vals))
    ks = sorted(per_k)
    mean = [np.mean([np.mean(v) for v in per_k[k].values()]) for k in ks]
    std = [np.std([np.mean(v) for v in per_k[k].values()]) for k in ks]
    return ks, np.array(mean), np.array(std)


def cross_person_sign_similarity(X, y, groups, classes, p1, p2):
    """Cosine similarity matrix between p1's mean sign vectors and p2's mean sign vectors."""
    Xs = StandardScaler().fit_transform(X)
    M1 = np.vstack([Xs[(groups == p1) & (y == c)].mean(axis=0) for c in classes])
    M2 = np.vstack([Xs[(groups == p2) & (y == c)].mean(axis=0) for c in classes])
    return cosine_similarity(M1, M2)


def waveform_correlation_per_sign(recs, classes, p1, p2):
    """Direct Pearson correlation of average 150-frame finger & wrist waveforms between p1 and p2."""
    out = {}
    for c in classes:
        X1 = np.mean([r["X"] for r in recs if r["label"] == c and r["person"] == p1], axis=0)
        X2 = np.mean([r["X"] for r in recs if r["label"] == c and r["person"] == p2], axis=0)

        f1, f2 = X1[:, :5].ravel(), X2[:, :5].ravel()
        fing_corr = np.corrcoef(f1, f2)[0, 1] if (f1.std() > 1e-6 and f2.std() > 1e-6) else 0.0

        w1 = np.hstack([X1[:, 5:6] / 90.0, np.sin(np.deg2rad(X1[:, 6:7])), np.cos(np.deg2rad(X1[:, 6:7]))]).ravel()
        w2 = np.hstack([X2[:, 5:6] / 90.0, np.sin(np.deg2rad(X2[:, 6:7])), np.cos(np.deg2rad(X2[:, 6:7]))]).ravel()
        wrist_corr = np.corrcoef(w1, w2)[0, 1] if (w1.std() > 1e-6 and w2.std() > 1e-6) else 0.0
        out[c] = (float(fing_corr), float(wrist_corr))
    return out


def who_is_signing(X, y, groups):
    out = {}
    for c in sorted(set(y)):
        m = y == c
        g = groups[m]
        counts = np.bincount(pd.factorize(g)[0])
        if len(counts) < 2 or counts.min() < 2:
            continue
        pred = stratified_cv(make_models()["LogReg"], X[m], g)
        if pred is not None:
            out[c] = (accuracy_score(g, pred), 1.0 / len(counts))
    return out


# =========================================================
# 4. Plots
# =========================================================
def plot_confusion(y, pred, classes, title, path):
    n = len(classes)
    cm = confusion_matrix(y, pred, labels=classes)
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    size = max(7.0, min(16.0, 2.5 + 0.55 * n))
    fig, ax = plt.subplots(figsize=(size, size))
    ax.imshow(cmn, vmin=0, vmax=1, cmap="Blues")
    fs = 8 if n <= 15 else 7
    for i in range(n):
        for j in range(n):
            if cm[i, j] > 0:
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=fs,
                        color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xticks(range(n))
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n))
    ax.set_yticklabels(classes, fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_similarity_matrix(sim, classes, p1, p2, path):
    n = len(classes)
    size = max(7.0, min(16.0, 2.8 + 0.55 * n))
    fig, ax = plt.subplots(figsize=(size, size * 0.92))
    im = ax.imshow(sim, vmin=-1, vmax=1, cmap="RdBu_r")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Cosine similarity")
    fs = 7 if n <= 16 else 6
    for i in range(n):
        best_j = int(np.argmax(sim[i]))
        for j in range(n):
            val = sim[i, j]
            if i == j or j == best_j or abs(val) > 0.55:
                weight = "bold" if i == j else "normal"
                ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                        fontsize=fs, fontweight=weight,
                        color="white" if abs(val) > 0.6 else "black")
    ax.set_xticks(range(n))
    ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n))
    ax.set_yticklabels(classes, fontsize=8)
    ax.set_xlabel(f"{p2} (mean sign profile)")
    ax.set_ylabel(f"{p1} (mean sign profile)")
    ax.set_title(f"Cross-Person Sign Correlation: {p1} vs {p2}\n"
                 f"(Bright red diagonal = same sign looks alike across both people)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_pca(X, y, groups, path):
    Z = PCA(2, random_state=0).fit_transform(StandardScaler().fit_transform(X))
    classes, people = sorted(set(y)), sorted(set(groups))
    cmap = plt.get_cmap("tab20" if len(classes) <= 20 else "hsv")
    markers = "o^sDv<>pPX*"

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.5), sharex=True, sharey=True)
    for i, c in enumerate(classes):
        m = y == c
        col = cmap(i / max(1, len(classes) - 1)) if len(classes) > 20 else cmap(i % 20)
        axes[0].scatter(Z[m, 0], Z[m, 1], s=20, alpha=0.7, color=col, label=c)
        cx, cy = Z[m, 0].mean(), Z[m, 1].mean()
        axes[0].text(cx, cy, c, fontsize=7.5, fontweight="bold",
                     ha="center", va="center",
                     bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.65, lw=0))

    for i, p in enumerate(people):
        m = groups == p
        axes[1].scatter(Z[m, 0], Z[m, 1], s=24, alpha=0.65,
                        marker=markers[i % len(markers)], label=p)

    axes[0].set_title("Coloured by SIGN (want tight, separated clusters)")
    axes[1].set_title("Coloured by PERSON (want overlapping clouds, not split)")
    axes[0].legend(fontsize=7, ncol=2, loc="best", framealpha=0.7)
    axes[1].legend(fontsize=9, loc="best")
    for a in axes:
        a.set_xlabel("PC1")
        a.set_ylabel("PC2")
        a.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_sign_health(df_signs, path):
    df = df_signs.sort_values("lopo_recall", ascending=True)
    y_pos = np.arange(len(df))
    h = 0.28
    fig, ax = plt.subplots(figsize=(10, max(5.0, 0.42 * len(df) + 1.5)))
    ax.barh(y_pos + h, df["within_acc"].fillna(0), height=h, label="Within-person CV recall", color="#4C78A8")
    ax.barh(y_pos, df["lopo_recall"], height=h, label="Cross-person LOPO recall", color="#F58518")
    ax.barh(y_pos - h, df["cos_sim"].clip(lower=0), height=h, label="Cross-person cosine sim (>=0)", color="#54A24B")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(df["sign"], fontsize=9)
    ax.set_xlim(0, 1.05)
    ax.set_xlabel("Score (higher = better)")
    ax.set_title("Per-Sign Health: Consistency Within Person vs Transfer Across People")
    ax.axvline(0.5, ls="--", color="gray", alpha=0.5)
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_waveform_comparison(recs, classes, p1, p2, path):
    """Overlay average 5-finger bends + wrist pitch for p1 (solid) vs p2 (dashed)."""
    n = len(classes)
    ncols = 4
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 2.7 * nrows), squeeze=False)
    t = np.arange(EXPECTED_FRAMES) / 50.0

    colors = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00"]
    for idx, c in enumerate(classes):
        ax = axes[idx // ncols][idx % ncols]
        X1 = np.mean([r["X"] for r in recs if r["label"] == c and r["person"] == p1], axis=0)
        X2 = np.mean([r["X"] for r in recs if r["label"] == c and r["person"] == p2], axis=0)
        for fi, col in enumerate(colors):
            ax.plot(t, X1[:, fi], color=col, lw=1.2, alpha=0.9)
            ax.plot(t, X2[:, fi], color=col, lw=1.2, ls="--", alpha=0.75)
        ax.plot(t, X1[:, 5], color="black", lw=1.1, alpha=0.7)
        ax.plot(t, X2[:, 5], color="black", lw=1.1, ls="--", alpha=0.5)
        ax.set_title(c, fontsize=9, fontweight="bold")
        ax.set_ylim(-100, 110)
        ax.grid(alpha=0.2)
        if idx % ncols == 0:
            ax.set_ylabel("Bend % / Pitch°", fontsize=7)
        if idx // ncols == nrows - 1:
            ax.set_xlabel("Time (s)", fontsize=7)

    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")

    handles = [
        plt.Line2D([0], [0], color="#e41a1c", lw=1.5, label="Pinky"),
        plt.Line2D([0], [0], color="#377eb8", lw=1.5, label="Ring"),
        plt.Line2D([0], [0], color="#4daf4a", lw=1.5, label="Middle"),
        plt.Line2D([0], [0], color="#984ea3", lw=1.5, label="Index"),
        plt.Line2D([0], [0], color="#ff7f00", lw=1.5, label="Thumb"),
        plt.Line2D([0], [0], color="black", lw=1.5, label="Wrist Pitch"),
        plt.Line2D([0], [0], color="gray", lw=1.5, ls="-", label=f"Solid = {p1}"),
        plt.Line2D([0], [0], color="gray", lw=1.5, ls="--", label=f"Dashed = {p2}"),
    ]
    fig.legend(handles=handles, loc="upper center", ncol=8, fontsize=8, frameon=False)
    fig.suptitle(f"Mean Waveforms per Sign: {p1} (solid) vs {p2} (dashed)", y=0.995, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_sample_curve(curves, chance, path):
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    for name, (ns, mean, std) in curves.items():
        if len(ns):
            ax.errorbar(ns, mean, yerr=std, marker="o", capsize=3, label=name)
    ax.axhline(chance, ls="--", c="gray", label=f"chance ({chance:.2f})")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Training samples per sign (from the other person)")
    ax.set_ylabel("Cross-person macro-F1")
    ax.set_title("Does collecting more samples per sign help transfer?")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_people_curve(curves, chance, path):
    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    for name, (ks, mean, std) in curves.items():
        ax.errorbar(ks, mean, yerr=std, marker="o", capsize=3, label=name)
    ax.axhline(chance, ls="--", c="gray", label=f"chance ({chance:.2f})")
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Number of people in TRAINING")
    ax.set_ylabel("Balanced accuracy on unseen person")
    ax.set_title("Does adding more people help?")
    ax.legend()
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# =========================================================
# 5. Main
# =========================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="dataset")
    ap.add_argument("--drop-flagged", action="store_true", help="exclude files that fail QC")
    args = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)

    recs = load_all(args.root)
    if not recs:
        raise SystemExit(f"No CSVs found under {args.root}/<label>/<person>/")

    # ---- 1. QC REPORT
    flagged = [r for r in recs if r["flags"]]
    print("=" * 74)
    print(f"1. DATASET & QUALITY CONTROL | Loaded: {len(recs)} files | QC-flagged: {len(flagged)}")
    print("=" * 74)
    if flagged:
        by_person = pd.Series([r["person"] for r in flagged]).value_counts()
        print("Flagged files per person:\n" + by_person.to_string() + "\n")
        for r in flagged[:30]:
            print(f"  {r['path']}: {', '.join(r['flags'])}")
        if len(flagged) > 30:
            print(f"  ... and {len(flagged) - 30} more (see {OUT_DIR}/qc_flagged.csv)")
        pd.DataFrame([{"path": r["path"], "flags": ";".join(r["flags"])} for r in flagged]
                     ).to_csv(os.path.join(OUT_DIR, "qc_flagged.csv"), index=False)

        kinds = ["finger_jump", "roll_wrap", "gyro_saturated", "bad_wrist_|a|", "frozen_stream"]
        tbl = pd.DataFrame({k: [any(f.startswith(k) for f in r["flags"]) for r in recs] for k in kinds})
        tbl["person"] = [r["person"] for r in recs]
        print("\nFlag rate BY PERSON:")
        print(tbl.groupby("person")[kinds].mean().round(2).to_string())
    if args.drop_flagged:
        recs = [r for r in recs if not r["flags"]]
        print(f"\n--drop-flagged active: continuing with {len(recs)} clean files")

    # ---- 2. COVERAGE TABLE
    y_all = np.array([r["label"] for r in recs], dtype=object)
    g_all = np.array([r["person"] for r in recs], dtype=object)
    people = sorted(set(g_all))
    all_classes = sorted(set(y_all))

    ct = pd.crosstab(g_all, y_all)
    print("\nFiles per person x sign:")
    print(ct.to_string())

    if len(all_classes) < 2 or len(people) < 2:
        raise SystemExit("Need at least 2 signs and 2 people to evaluate cross-person correlation.")

    shared_classes = [c for c in all_classes if all(ct.loc[p, c] > 0 for p in people)]
    missing_classes = [c for c in all_classes if c not in shared_classes]
    if missing_classes:
        print(f"\n[NOTE] Signs not yet recorded by all people (excluded from cross-person tests): {missing_classes}")
    if len(shared_classes) < 2:
        raise SystemExit("Need at least 2 signs recorded by BOTH people for cross-person analysis.")

    # ---- 3. WITHIN-PERSON CONSISTENCY
    print("\n" + "=" * 74)
    print("2. WITHIN-PERSON CONSISTENCY (Is each person internally repeatable?)")
    print("=" * 74)
    X_all = np.vstack([extract_features(r["X"]) for r in recs])
    within_per_sign = {c: [] for c in shared_classes}
    within_summary = []
    for p in people:
        m = g_all == p
        yp, Xp = y_all[m], X_all[m]
        vc = pd.Series(yp).value_counts()
        valid_c = vc[vc >= 2].index.tolist()
        mv = np.isin(yp, valid_c)
        if len(valid_c) < 2:
            continue
        pred_lr = stratified_cv(make_models()["LogReg"], Xp[mv], yp[mv])
        pred_rf = stratified_cv(make_models()["RandForest"], Xp[mv], yp[mv])
        if pred_lr is None:
            continue
        within_summary.append({
            "person": p, "files": int(mv.sum()), "signs": len(valid_c),
            "LogReg_acc": accuracy_score(yp[mv], pred_lr),
            "LogReg_macroF1": f1_score(yp[mv], pred_lr, average="macro"),
            "RF_macroF1": f1_score(yp[mv], pred_rf, average="macro"),
        })
        for c in shared_classes:
            mc = yp[mv] == c
            if mc.sum() > 0:
                within_per_sign[c].append(float(np.mean(pred_lr[mc] == c)))
    if within_summary:
        print(pd.DataFrame(within_summary).round(3).to_string(index=False))

    # Filter to shared signs for fair cross-person evaluation
    shared_recs = [r for r in recs if r["label"] in shared_classes]
    y = np.array([r["label"] for r in shared_recs], dtype=object)
    groups = np.array([r["person"] for r in shared_recs], dtype=object)
    X = np.vstack([extract_features(r["X"]) for r in shared_recs])
    X_pnorm = person_normalize(X, groups)
    chance = 1.0 / len(shared_classes)

    print(f"\nShared-sign dataset: {len(shared_recs)} files | {len(shared_classes)} signs | "
          f"{len(people)} people ({', '.join(people)}) | chance = {chance:.3f}")

    # ---- 4. POOLED RANDOM CV vs CROSS-PERSON (RAW vs PERSON-NORMALIZED)
    print("\n" + "=" * 74)
    print("3. POOLED RANDOM CV (leaky) vs CROSS-PERSON TRANSFER (honest LOPO)")
    print("=" * 74)
    models = make_models()
    lopo_raw_preds, lopo_norm_preds = {}, {}
    rows = []
    for name, model in models.items():
        pr = stratified_cv(model, X, y)
        pl_raw = lopo(model, X, y, groups)
        pl_norm = lopo(model, X_pnorm, y, groups)
        lopo_raw_preds[name] = pl_raw
        lopo_norm_preds[name] = pl_norm
        rows.append({
            "model": name,
            "random_acc": accuracy_score(y, pr) if pr is not None else np.nan,
            "LOPO_raw_acc": accuracy_score(y, pl_raw),
            "LOPO_raw_F1": f1_score(y, pl_raw, average="macro"),
            "LOPO_pnorm_acc": accuracy_score(y, pl_norm),
            "LOPO_pnorm_F1": f1_score(y, pl_norm, average="macro"),
        })
    print(pd.DataFrame(rows).round(3).to_string(index=False))
    print("  (* LOPO_pnorm removes each person's average baseline offset. If pnorm >> raw,")
    print("     both people share the same sign pattern with a calibration/hand-size offset.)")

    best_name = max((n for n in models if "dummy" not in n),
                    key=lambda n: f1_score(y, lopo_raw_preds[n], average="macro"))
    best_pred = lopo_raw_preds[best_name]
    best_norm_name = max((n for n in models if "dummy" not in n),
                         key=lambda n: f1_score(y, lopo_norm_preds[n], average="macro"))
    best_norm_pred = lopo_norm_preds[best_norm_name]

    print(f"\nBest raw cross-person model: {best_name}")
    for p in people:
        m = groups == p
        print(f"  Train on others -> Test on {p:>10}: "
              f"raw acc = {accuracy_score(y[m], best_pred[m]):.3f} | "
              f"pnorm acc = {accuracy_score(y[m], best_norm_pred[m]):.3f}  ({m.sum()} files)")

    plot_confusion(y, best_pred, shared_classes,
                   f"{best_name} — Cross-Person LOPO (Raw Features)",
                   os.path.join(OUT_DIR, "confusion_lopo_raw.png"))
    plot_confusion(y, best_norm_pred, shared_classes,
                   f"{best_norm_name} — Cross-Person LOPO (Person-Normalized)",
                   os.path.join(OUT_DIR, "confusion_lopo_pnorm.png"))

    # ---- 5. PERMUTATION TEST
    print("\n" + "=" * 74)
    print("4. PERMUTATION TEST (Is cross-person signal real or luck?)")
    print("=" * 74)
    real_f1 = f1_score(y, lopo_raw_preds["LogReg"], average="macro")
    null_f1 = permutation_test(models["LogReg"], X, y, groups, n_perm=40)
    pval = (np.sum(null_f1 >= real_f1) + 1) / (len(null_f1) + 1)
    print(f"Real LOPO macro-F1 (LogReg): {real_f1:.3f}")
    print(f"Shuffled-label macro-F1:     {null_f1.mean():.3f} +/- {null_f1.std():.3f}  (max {null_f1.max():.3f})")
    print(f"Permutation p-value:         {pval:.3f}  ({'STATISTICALLY SIGNIFICANT' if pval < 0.05 else 'NOT SIGNIFICANT'})")

    # ---- 6. CROSS-PERSON CORRELATION & PER-SIGN BREAKDOWN
    p1, p2 = people[0], people[1]
    sim = cross_person_sign_similarity(X, y, groups, shared_classes, p1, p2)
    wf_corr = waveform_correlation_per_sign(shared_recs, shared_classes, p1, p2)
    diag_sim = np.diag(sim)
    top1_match = np.mean([np.argmax(sim[i]) == i for i in range(len(shared_classes))])

    print("\n" + "=" * 74)
    print(f"5. CROSS-PERSON CORRELATION ({p1} vs {p2}) & PER-SIGN BREAKDOWN")
    print("=" * 74)
    print(f"Mean same-sign cosine similarity (diagonal): {diag_sim.mean():.3f} "
          f"(off-diagonal mean: {(sim.sum() - diag_sim.sum()) / (sim.size - len(diag_sim)):.3f})")
    print(f"Nearest-centroid match rate ({p1} -> {p2}):   {top1_match:.1%} "
          f"({int(round(top1_match * len(shared_classes)))}/{len(shared_classes)} signs)")

    sign_rows = []
    for i, c in enumerate(shared_classes):
        m = y == c
        best_match_sign = shared_classes[int(np.argmax(sim[i]))]
        f_corr, w_corr = wf_corr[c]
        sign_rows.append({
            "sign": c,
            "files": int(m.sum()),
            "within_acc": float(np.mean(within_per_sign[c])) if within_per_sign[c] else np.nan,
            "lopo_recall": float(np.mean(best_pred[m] == c)),
            "pnorm_recall": float(np.mean(best_norm_pred[m] == c)),
            "cos_sim": float(diag_sim[i]),
            "finger_r": f_corr,
            "wrist_r": w_corr,
            "closest_in_p2": best_match_sign if best_match_sign != c else "OK (self)",
        })
    df_signs = pd.DataFrame(sign_rows).sort_values("lopo_recall", ascending=False)
    print("\n" + df_signs.round(2).to_string(index=False))
    df_signs.to_csv(os.path.join(OUT_DIR, "per_sign_health.csv"), index=False)

    cm = confusion_matrix(y, best_pred, labels=shared_classes)
    pairs = [(cm[i, j], shared_classes[i], shared_classes[j])
             for i in range(len(shared_classes))
             for j in range(len(shared_classes)) if i != j and cm[i, j] > 0]
    print("\nTop cross-person confusions (true -> predicted):")
    for n_err, a, b in sorted(pairs, reverse=True)[:12]:
        print(f"  {a:>14} -> {b:<14} {n_err:3d}x  ({n_err / (y == a).sum():.0%} of {a})")

    # ---- 7. PERSON FINGERPRINT
    print("\n" + "=" * 74)
    print("6. PERSON FINGERPRINT (Can a model tell who is signing within each sign?)")
    print("=" * 74)
    ws = who_is_signing(X, y, groups)
    if ws:
        mean_pid = np.mean([v[0] for v in ws.values()])
        print(f"Average person-ID accuracy within same sign: {mean_pid:.2f} (chance {1.0/len(people):.2f})")
        print("  (High value with 2 people is normal due to hand size/glove fit; adding more people fixes this.)")

    # ---- 8. LEARNING CURVES
    print("\n" + "=" * 74)
    print("7. LEARNING CURVE (Cross-person macro-F1 vs #samples per sign)")
    print("=" * 74)
    s_curves = {}
    for name in ("LogReg", "RandForest"):
        ns, mean, std = sample_count_curve(models[name], X, y, groups)
        s_curves[name] = (ns, mean, std)
        if len(ns):
            print(f"  {name:>10}: " + "  ".join(f"{n} smp -> {m:.2f}" for n, m in zip(ns, mean)))
    plot_sample_curve(s_curves, chance, os.path.join(OUT_DIR, "learning_curve_samples.png"))

    if len(people) >= 3:
        p_curves = {}
        for name in ("LogReg", "RandForest"):
            ks, mean, std = people_curve(models[name], X, y, groups)
            p_curves[name] = (ks, mean, std)
            print(f"  {name:>10} (by #people): " + "  ".join(f"{k} ppl -> {m:.2f}" for k, m in zip(ks, mean)))
        plot_people_curve(p_curves, chance, os.path.join(OUT_DIR, "learning_curve_people.png"))

    # ---- 9. PLOTS
    plot_similarity_matrix(sim, shared_classes, p1, p2, os.path.join(OUT_DIR, "cross_person_similarity.png"))
    plot_pca(X, y, groups, os.path.join(OUT_DIR, "pca_sign_vs_person.png"))
    plot_sign_health(df_signs, os.path.join(OUT_DIR, "sign_health_summary.png"))
    plot_waveform_comparison(shared_recs, shared_classes, p1, p2, os.path.join(OUT_DIR, "sign_waveforms_comparison.png"))

    # ---- 10. FINAL PROGRESS VERDICT
    mean_within = float(np.mean([r["LogReg_macroF1"] for r in within_summary])) if within_summary else 0.0
    best_raw_f1 = float(f1_score(y, best_pred, average="macro"))
    best_norm_f1 = float(f1_score(y, best_norm_pred, average="macro"))
    weak_signs = df_signs[df_signs["lopo_recall"] < 0.4]["sign"].tolist()

    print("\n" + "=" * 74)
    print("PROGRESS VERDICT")
    print("=" * 74)
    print(f"  * Within-person repeatability : {mean_within:.1%} macro-F1  "
          f"({'GREAT' if mean_within >= 0.85 else 'MODERATE' if mean_within >= 0.65 else 'NEEDS WORK'})")
    print(f"  * Cross-person raw transfer   : {best_raw_f1:.1%} macro-F1  (vs {chance:.1%} chance, p={pval:.3f})")
    print(f"  * Cross-person w/ person-norm : {best_norm_f1:.1%} macro-F1")
    print(f"  * Same-sign cosine similarity : {diag_sim.mean():.2f}  (nearest-centroid match: {top1_match:.1%})")
    if weak_signs:
        print(f"  * Weakest signs across people : {', '.join(weak_signs)}")
        print("    -> Inspect sign_waveforms_comparison.png for these signs to check if")
        print("       both people performed the gesture slightly differently.")
    else:
        print("  * No severely failing signs across people!")
    print(f"\nSaved all plots & CSVs to ./{OUT_DIR}/:")
    for fn in sorted(os.listdir(OUT_DIR)):
        print(f"  - {OUT_DIR}/{fn}")


if __name__ == "__main__":
    main()