#!/usr/bin/env python3
"""
NSL glove dataset analyzer v3  (built for 20-60 people, not 2-3)

Layout expected:  dataset/<label>/<person>/<ID>_sample_NNN.csv   (150 x 13 each)
Optional (written by collect_dataset v2): dataset/sample_log.csv, dataset/sessions.csv

Run from the folder that contains dataset/:
    python3 analyze_dataset_v3.py                  # full analysis (can take a while with 28+ people)
    python3 analyze_dataset_v3.py --quick          # no RandomForest, fewer curve repeats
    python3 analyze_dataset_v3.py --drop-flagged   # drop hard-QC-failed files before modelling
    python3 analyze_dataset_v3.py --jobs 8         # CPU cores to use (default: all but one)
    python3 analyze_dataset_v3.py --perm 100       # optional permutation test (slow)
    python3 analyze_dataset_v3.py --tsne           # extra t-SNE plot

Frozen final test set (do this once the new people are recorded):
    python3 analyze_dataset_v3.py --reserve NameA,NameB,NameC            # develop WITHOUT these people
    python3 analyze_dataset_v3.py --reserve NameA,NameB,NameC --final-eval   # score them ONCE, at the very end

Everything is written to analysis_out/ (PNG plots, CSV tables, REPORT.md).
Needs: numpy pandas scipy scikit-learn matplotlib joblib
"""
import argparse
import glob
import hashlib
import os
import re
import warnings

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from scipy.stats import spearmanr
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score)
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")

EXPECTED_FRAMES = 150
FS = 50.0
COLS = ["pinky", "ring", "middle", "index", "thumb",
        "pitch", "roll", "wax", "way", "waz", "wgx", "wgy", "wgz"]
FINGERS = COLS[:5]

# QC thresholds (match collect_dataset v2 where possible)
JUMP_PCT = 30.0          # finger change >30 % in one 20 ms frame is physically implausible -> glitch
MAX_JUMPS_OK = 3         # collector tolerates up to 3
JUMPS_SEVERE = 10        # more than this = hard failure
GYRO_CLIP = 1900.0       # +/-2000 dps range
A_RANGE = (0.75, 1.40)   # wrist |a| median in g

REPORT = []


def say(s=""):
    print(s)
    REPORT.append(s)


def section(title):
    say("\n" + "=" * 78)
    say(title)
    say("=" * 78)


def table(df, digits=3):
    return df.round(digits).to_string(index=False)


# =========================================================
# 1. Loading, provenance, QC
# =========================================================
def load_all(root):
    recs = []
    for path in sorted(glob.glob(os.path.join(root, "*", "*", "*.csv"))):
        parts = os.path.normpath(path).split(os.sep)
        label, person = parts[-3], parts[-2]
        try:
            X = pd.read_csv(path)[COLS].to_numpy(dtype=float)
        except Exception as e:
            print(f"  [SKIP] {path}: {e}")
            continue
        m = re.match(r"^(.*)_sample_(\d+)\.csv$", parts[-1])
        recs.append({"path": os.path.normpath(path), "label": label, "person": person,
                     "sid": m.group(1) if m else "?", "num": int(m.group(2)) if m else -1, "X": X})
    return recs


def attach_provenance(recs, root):
    """Files written by collector v2 appear in sample_log.csv; older files are 'legacy'."""
    sess, forced = {}, set()
    log_path = os.path.join(root, "sample_log.csv")
    if os.path.exists(log_path):
        try:
            lg = pd.read_csv(log_path)
            for _, row in lg.iterrows():
                sess[os.path.normpath(str(row["file"]))] = str(row["session_id"])
        except Exception as e:
            print(f"  [WARN] could not read {log_path}: {e}")
    sp = os.path.join(root, "sessions.csv")
    if os.path.exists(sp):
        try:
            ss = pd.read_csv(sp)
            forced = set(ss.loc[ss["forced_steps"].fillna("").astype(str).str.len() > 0, "session_id"].astype(str))
        except Exception:
            pass
    for r in recs:
        r["session"] = sess.get(r["path"], "")
        r["provenance"] = "logged(v2)" if r["session"] else "legacy"
        r["forced"] = r["session"] in forced if r["session"] else False


def qc_one(X):
    """Returns (hard_flags, soft_flags, metrics). Hard = unusable/suspicious, soft = just noted."""
    hard, soft = [], []
    if X.shape != (EXPECTED_FRAMES, len(COLS)):
        return ["bad_shape"], [], {}
    if not np.isfinite(X).all():
        return ["nan"], [], {}
    fing = X[:, :5]
    d = np.abs(np.diff(fing, axis=0))
    n_jumps = int((d > JUMP_PCT).sum())
    a_med = float(np.median(np.linalg.norm(X[:, 7:10], axis=1)))
    gyro_clip = float((np.abs(X[:, 10:13]).max(axis=1) >= GYRO_CLIP).mean())
    roll_wrap = bool(np.abs(np.diff(X[:, 6])).max() > 180)
    if n_jumps > JUMPS_SEVERE:
        hard.append(f"jumps_severe({n_jumps})")
    elif n_jumps > MAX_JUMPS_OK:
        soft.append(f"jumps({n_jumps})")
    if not A_RANGE[0] <= a_med <= A_RANGE[1]:
        hard.append(f"bad_|a|({a_med:.2f}g)")
    frozen = [FINGERS[i] for i in range(5) if fing[:, i].std() < 1e-6 and 0.5 < fing[:, i].mean() < 99.5]
    if frozen:
        hard.append("frozen:" + "/".join(frozen))
    if gyro_clip > 0.02:
        soft.append(f"gyro_clip({gyro_clip:.0%})")
    if roll_wrap:
        soft.append("roll_wrap")
    met = {"n_jumps": n_jumps, "max_jump": float(d.max()), "wrist_a_med": a_med, "gyro_clip": gyro_clip}
    for i, n in enumerate(FINGERS):
        met["peak_" + n] = float(fing[:, i].max())
    return hard, soft, met


def run_qc(recs):
    seen = {}
    rows = []
    for r in recs:
        hard, soft, met = qc_one(r["X"])
        if "bad_shape" not in hard and "nan" not in hard:
            h = hashlib.md5(r["X"].tobytes()).hexdigest()
            if h in seen:
                hard.append("duplicate_of:" + os.path.basename(seen[h]))
            else:
                seen[h] = r["path"]
        r["hard"], r["soft"] = hard, soft
        r["usable"] = not any(f.startswith(("bad_shape", "nan")) for f in hard)
        row = {"path": r["path"], "label": r["label"], "person": r["person"], "sid": r["sid"],
               "provenance": r["provenance"], "session": r["session"],
               "hard_flags": ";".join(hard), "soft_flags": ";".join(soft), "is_hard": bool(hard)}
        row.update(met)
        rows.append(row)
    return pd.DataFrame(rows)


# =========================================================
# 2. Features
# =========================================================
def extract_features(X):
    fing = X[:, :5]
    pitch = X[:, 5:6]
    roll_rad = np.deg2rad(X[:, 6])
    pose = np.hstack([fing, pitch, np.sin(roll_rad)[:, None], np.cos(roll_rad)[:, None], X[:, 7:10]])
    gyr = X[:, 10:13]
    f = [
        pose.mean(0), pose.std(0), pose.min(0), pose.max(0),
        np.percentile(pose, 90, axis=0) - np.percentile(pose, 10, axis=0),
        pose[:20].mean(0), pose[-30:].mean(0),
        np.concatenate([s.mean(0) for s in np.array_split(pose[:, :8], 5)]),
        np.abs(gyr).mean(0), np.abs(gyr).max(0), gyr.std(0),
        np.abs(np.diff(fing, axis=0)).sum(0),
    ]
    return np.nan_to_num(np.concatenate([np.ravel(a) for a in f]))


def person_normalize(X, groups):
    """ORACLE: z-scores each person with statistics of ALL their recordings (needs the whole
    session in advance, so it is NOT deployable; it is an upper bound)."""
    Xn = np.empty_like(X, dtype=float)
    for p in set(groups):
        m = groups == p
        mu, sd = X[m].mean(0), X[m].std(0)
        sd[sd < 1e-6] = 1.0
        Xn[m] = (X[m] - mu) / sd
    return Xn


def idle_offset_normalize(X, y, groups, idle_label):
    """DEPLOYABLE-style: subtract each person's mean 'idle' feature vector (a short enrolment).
    Returns None if some person has no idle samples."""
    Xn = np.array(X, dtype=float)
    for p in set(groups):
        m = (groups == p) & (y == idle_label)
        if m.sum() == 0:
            return None
        Xn[groups == p] -= X[m].mean(0)
    return Xn


# =========================================================
# 3. Models & evaluation helpers
# =========================================================
def make_models(inner_jobs=1, quick=False):
    m = {
        "LogReg": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=1.0)),
        "RBF-SVM": make_pipeline(StandardScaler(), SVC(kernel="rbf", C=3.0, gamma="scale")),
    }
    if not quick:
        m["RandForest"] = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=inner_jobs)
    m["Majority(dummy)"] = DummyClassifier(strategy="most_frequent")
    return m


def _fit_predict(model, Xtr, ytr, Xte):
    return clone(model).fit(Xtr, ytr).predict(Xte)


def lopo(model, X, y, groups, jobs):
    people = sorted(set(groups))
    res = Parallel(n_jobs=jobs)(
        delayed(_fit_predict)(model, X[groups != p], y[groups != p], X[groups == p]) for p in people)
    pred = np.empty(len(y), dtype=y.dtype)
    for p, r in zip(people, res):
        pred[groups == p] = r
    return pred


def stratified_cv(model, X, y, seed=0):
    _, counts = np.unique(y, return_counts=True)
    k = min(5, int(counts.min()))
    if k < 2:
        return None
    pred = np.empty(len(y), dtype=y.dtype)
    for tr, te in StratifiedKFold(k, shuffle=True, random_state=seed).split(X, y):
        pred[te] = clone(model).fit(X[tr], y[tr]).predict(X[te])
    return pred


def boot_ci(vals, n=2000, seed=0):
    """95 % CI of the mean, resampling PEOPLE (the unit of generalisation)."""
    vals = np.asarray(vals, dtype=float)
    rng = np.random.default_rng(seed)
    means = [vals[rng.integers(0, len(vals), len(vals))].mean() for _ in range(n)]
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def person_table(y, pred, groups):
    rows = []
    for p in sorted(set(groups)):
        m = groups == p
        rows.append({"person": p, "files": int(m.sum()),
                     "acc": float(np.mean(pred[m] == y[m])),
                     "macroF1": float(f1_score(y[m], pred[m], average="macro"))})
    return pd.DataFrame(rows)


def top_confusions(y, pred, groups, k=15):
    wrong = y != pred
    if wrong.sum() == 0:
        return pd.DataFrame(columns=["true", "pred", "n", "pct_of_true", "main_people"])
    df = pd.DataFrame({"true": y[wrong], "pred": pred[wrong], "person": groups[wrong]})
    tot = pd.Series(y).value_counts()
    g = df.groupby(["true", "pred"]).agg(
        n=("person", "size"),
        main_people=("person", lambda s: ", ".join(f"{p}({c})" for p, c in s.value_counts().head(3).items()))
    ).reset_index().sort_values("n", ascending=False).head(k)
    g["pct_of_true"] = [row["n"] / tot[row["true"]] for _, row in g.iterrows()]
    return g[["true", "pred", "n", "pct_of_true", "main_people"]]


def _score_people_task(model, X, y, groups, held, chosen):
    tr = np.isin(groups, chosen)
    te = groups == held
    pred = clone(model).fit(X[tr], y[tr]).predict(X[te])
    return held, len(chosen), f1_score(y[te], pred, average="macro")


def people_curve(model, X, y, groups, ks, n_hold, repeats, seed, jobs):
    """Macro-F1 on an unseen person vs number of people in training."""
    rng = np.random.default_rng(seed)
    people = sorted(set(groups))
    holds = list(rng.choice(people, size=min(n_hold, len(people)), replace=False))
    tasks = []
    for h in holds:
        others = [p for p in people if p != h]
        for k in ks:
            if k > len(others):
                continue
            for _ in range(1 if k == len(others) else repeats):
                tasks.append((h, list(rng.choice(others, size=k, replace=False))))
    res = Parallel(n_jobs=jobs)(delayed(_score_people_task)(model, X, y, groups, h, c) for h, c in tasks)
    df = pd.DataFrame(res, columns=["held", "k", "f1"]).groupby(["k", "held"]).f1.mean().reset_index()
    agg = df.groupby("k").f1.agg(["mean", "std"]).reset_index().fillna(0.0)
    return agg["k"].to_numpy(), agg["mean"].to_numpy(), agg["std"].to_numpy()


def _score_idx_task(model, X, y, groups, held, n, idx):
    te = groups == held
    pred = clone(model).fit(X[idx], y[idx]).predict(X[te])
    return held, n, f1_score(y[te], pred, average="macro")


def samples_curve(model, X, y, groups, ns, n_hold, repeats, seed, jobs):
    """Macro-F1 on an unseen person vs repetitions per sign per training person."""
    rng = np.random.default_rng(seed)
    people = sorted(set(groups))
    cells = {}
    for i, (p, c) in enumerate(zip(groups, y)):
        cells.setdefault((p, c), []).append(i)
    holds = list(rng.choice(people, size=min(n_hold, len(people)), replace=False))
    tasks = []
    for h in holds:
        for n in ns:
            for _ in range(repeats):
                idx = []
                for (p, c), lst in cells.items():
                    if p != h:
                        idx.extend(rng.choice(lst, size=min(n, len(lst)), replace=False))
                tasks.append((h, n, np.array(idx)))
    res = Parallel(n_jobs=jobs)(delayed(_score_idx_task)(model, X, y, groups, h, n, idx) for h, n, idx in tasks)
    df = pd.DataFrame(res, columns=["held", "n", "f1"]).groupby(["n", "held"]).f1.mean().reset_index()
    agg = df.groupby("n").f1.agg(["mean", "std"]).reset_index().fillna(0.0)
    return agg["n"].to_numpy(), agg["mean"].to_numpy(), agg["std"].to_numpy()


def project_curve(ks, means, targets):
    """Rough power-law extrapolation of the error. Optimistic: assumes the same kind of people."""
    ks = np.asarray(ks, float)
    err = np.clip(1.0 - np.asarray(means, float), 1e-3, None)
    sel = ks >= 2
    if sel.sum() < 3:
        return None
    b, a = np.polyfit(np.log(ks[sel]), np.log(err[sel]), 1)
    if b >= 0:
        return None
    return {t: float(1.0 - np.exp(a) * t ** b) for t in targets}


# =========================================================
# 4. Plots
# =========================================================
def plot_heat(M, rows, cols, title, path, vmin=0.0, vmax=1.0, cmap="viridis",
              annotate="low", thresh=0.8, fmt="{:.2f}", cbar="", fs=6):
    P, C = M.shape
    fig, ax = plt.subplots(figsize=(max(8, 0.55 * C + 3), max(4, 0.32 * P + 2)))
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad("#dddddd")
    im = ax.imshow(np.ma.masked_invalid(M), vmin=vmin, vmax=vmax, cmap=cm, aspect="auto")
    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, label=cbar)
    for i in range(P):
        for j in range(C):
            v = M[i, j]
            if np.isnan(v):
                continue
            if annotate == "all" or (annotate == "low" and v < thresh):
                rgb = im.cmap(im.norm(v))[:3]
                ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=fs,
                        color="white" if np.mean(rgb) < 0.5 else "black")
    ax.set_xticks(range(C))
    ax.set_xticklabels(cols, rotation=60, ha="right", fontsize=8)
    ax.set_yticks(range(P))
    ax.set_yticklabels(rows, fontsize=8)
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_confusion(y, pred, classes, title, path):
    n = len(classes)
    cm = confusion_matrix(y, pred, labels=classes)
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    size = max(7.0, min(16.0, 2.5 + 0.55 * n))
    fig, ax = plt.subplots(figsize=(size, size))
    ax.imshow(cmn, vmin=0, vmax=1, cmap="Blues")
    for i in range(n):
        for j in range(n):
            if cm[i, j] > 0:
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=7 if n > 15 else 8,
                        color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xticks(range(n)); ax.set_xticklabels(classes, rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(n)); ax.set_yticklabels(classes, fontsize=8)
    ax.set_xlabel("Predicted"); ax.set_ylabel("True")
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_person_accuracy(pt, ci, path, legacy_people):
    pt = pt.sort_values("acc")
    colors = ["#E4572E" if p in legacy_people else "#4C78A8" for p in pt["person"]]
    fig, ax = plt.subplots(figsize=(8, max(4, 0.32 * len(pt) + 1.5)))
    ax.barh(pt["person"], pt["acc"], color=colors)
    ax.axvline(pt["acc"].mean(), color="k", ls="--", lw=1, label=f"mean {pt['acc'].mean():.3f}")
    ax.axvspan(ci[0], ci[1], color="k", alpha=0.12, label=f"95% CI of mean [{ci[0]:.3f}, {ci[1]:.3f}]")
    ax.set_xlim(max(0, pt["acc"].min() - 0.05), 1.005)
    ax.set_xlabel("Accuracy on that person when trained on everybody else")
    ax.set_title("Leave-one-person-out accuracy per person\n(orange = person has legacy / pre-v2-logged files)")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_person_qc(dfq, path):
    d = dfq[dfq.path.isin(dfq.path)]
    g = d.groupby("person").agg(
        hard=("is_hard", "mean"),
        jumps=("n_jumps", lambda s: float((s.dropna() > MAX_JUMPS_OK).mean())))
    peaks = d.groupby("person")[["peak_" + n for n in FINGERS]].median()
    g = g.loc[peaks.index]
    order = g.sort_values("jumps").index
    fig, axes = plt.subplots(1, 2, figsize=(13, max(4, 0.32 * len(g) + 2)))
    y = np.arange(len(order))
    axes[0].barh(y - 0.2, g.loc[order, "jumps"], height=0.4, label=f"files with >{MAX_JUMPS_OK} jump frames", color="#F58518")
    axes[0].barh(y + 0.2, g.loc[order, "hard"], height=0.4, label="files failing hard QC", color="#E4572E")
    axes[0].set_yticks(y); axes[0].set_yticklabels(order, fontsize=8)
    axes[0].set_xlim(0, 1); axes[0].legend(fontsize=8, loc="lower right")
    axes[0].set_title("QC flag rate per person"); axes[0].grid(axis="x", alpha=0.25)
    pk = peaks.loc[order].to_numpy()
    im = axes[1].imshow(pk, vmin=0, vmax=100, cmap="magma", aspect="auto")
    for i in range(pk.shape[0]):
        for j in range(pk.shape[1]):
            axes[1].text(j, i, f"{pk[i, j]:.0f}", ha="center", va="center", fontsize=7,
                         color="white" if pk[i, j] < 55 else "black")
    axes[1].set_xticks(range(5)); axes[1].set_xticklabels(FINGERS, fontsize=8)
    axes[1].set_yticks(y); axes[1].set_yticklabels(order, fontsize=8)
    axes[1].set_title("Median PEAK bend % per finger (all signs)\nlow = calibration range too big / finger not used")
    fig.colorbar(im, ax=axes[1], fraction=0.04, pad=0.02)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
    return g, peaks


def plot_waveform_grid(W, people, classes, path):
    n = len(classes)
    ncols = 4
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 2.8 * nrows), squeeze=False)
    t = np.arange(EXPECTED_FRAMES) / FS
    colors = ["#e41a1c", "#377eb8", "#4daf4a", "#984ea3", "#ff7f00"]
    for idx, c in enumerate(classes):
        ax = axes[idx // ncols][idx % ncols]
        arr = np.stack([W[(p, c)] for p in people if (p, c) in W])
        mu, sd = arr.mean(0), arr.std(0)
        for fi, col in enumerate(colors):
            ax.plot(t, mu[:, fi], color=col, lw=1.3)
            ax.fill_between(t, mu[:, fi] - sd[:, fi], mu[:, fi] + sd[:, fi], color=col, alpha=0.12, lw=0)
        ax.plot(t, mu[:, 5], color="black", lw=1.0, ls="--")
        ax.set_title(f"{c}  (n={arr.shape[0]} people)", fontsize=9, fontweight="bold")
        ax.set_ylim(-100, 110)
        ax.grid(alpha=0.2)
    for idx in range(n, nrows * ncols):
        axes[idx // ncols][idx % ncols].axis("off")
    handles = [plt.Line2D([0], [0], color=c, lw=2, label=f) for c, f in zip(colors, FINGERS)]
    handles.append(plt.Line2D([0], [0], color="k", lw=1.5, ls="--", label="wrist pitch"))
    fig.legend(handles=handles, loc="upper center", ncol=6, fontsize=8, frameon=False)
    fig.suptitle("Mean waveform per sign across ALL people (band = spread between people)", y=0.998, fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_pca(X, y, groups, path):
    Z = PCA(2, random_state=0).fit_transform(StandardScaler().fit_transform(X))
    classes, people = sorted(set(y)), sorted(set(groups))
    fig, axes = plt.subplots(1, 2, figsize=(17, 7), sharex=True, sharey=True)
    cs = plt.get_cmap("tab20")
    for i, c in enumerate(classes):
        m = y == c
        axes[0].scatter(Z[m, 0], Z[m, 1], s=10, alpha=0.6, color=cs(i % 20))
        axes[0].text(Z[m, 0].mean(), Z[m, 1].mean(), c, fontsize=7, fontweight="bold", ha="center", va="center",
                     bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.65, lw=0))
    cp = plt.get_cmap("turbo")
    for i, p in enumerate(people):
        m = groups == p
        axes[1].scatter(Z[m, 0], Z[m, 1], s=10, alpha=0.55, color=cp(i / max(1, len(people) - 1)), label=p)
    axes[0].set_title("Coloured by SIGN (want separated clusters)")
    axes[1].set_title("Coloured by PERSON (want overlapping clouds)")
    axes[1].legend(fontsize=6, ncol=2, loc="center left", bbox_to_anchor=(1.0, 0.5))
    for a in axes:
        a.set_xlabel("PC1"); a.set_ylabel("PC2"); a.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(path, dpi=125)
    plt.close(fig)


def plot_tsne(X, y, groups, path, seed=0):
    from sklearn.manifold import TSNE
    Xs = StandardScaler().fit_transform(X)
    Z = TSNE(2, perplexity=min(30, max(5, len(X) // 50)), random_state=seed, init="pca").fit_transform(Xs)
    classes, people = sorted(set(y)), sorted(set(groups))
    fig, axes = plt.subplots(1, 2, figsize=(17, 7))
    cs = plt.get_cmap("tab20")
    for i, c in enumerate(classes):
        m = y == c
        axes[0].scatter(Z[m, 0], Z[m, 1], s=8, alpha=0.6, color=cs(i % 20))
        axes[0].text(Z[m, 0].mean(), Z[m, 1].mean(), c, fontsize=7, fontweight="bold", ha="center")
    cp = plt.get_cmap("turbo")
    for i, p in enumerate(people):
        m = groups == p
        axes[1].scatter(Z[m, 0], Z[m, 1], s=8, alpha=0.55, color=cp(i / max(1, len(people) - 1)), label=p)
    axes[1].legend(fontsize=6, ncol=2, loc="center left", bbox_to_anchor=(1.0, 0.5))
    axes[0].set_title("t-SNE by sign"); axes[1].set_title("t-SNE by person")
    fig.tight_layout()
    fig.savefig(path, dpi=125)
    plt.close(fig)


def plot_curve(x, mean, std, xlabel, title, path, chance, projection=None, extra_label=""):
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.errorbar(x, mean, yerr=std, marker="o", capsize=3, label="measured (mean +/- std over held-out people)")
    if projection:
        px = sorted(projection)
        ax.plot(px, [projection[k] for k in px], "r--", marker="x", label="rough power-law projection" + extra_label)
    ax.axhline(chance, ls=":", c="gray", label=f"chance ({chance:.2f})")
    lo = max(0.0, min(float(np.min(mean - std)), 0.9) - 0.03)
    ax.set_ylim(lo, 1.005)
    ax.set_xlabel(xlabel); ax.set_ylabel("Macro-F1 on an unseen person")
    ax.set_title(title, fontsize=10)
    ax.grid(alpha=0.25); ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_sign_summary(df, path):
    d = df.sort_values("lopo_f1")
    y = np.arange(len(d))
    h = 0.38
    fig, ax = plt.subplots(figsize=(9, max(5, 0.36 * len(d) + 1.5)))
    ax.barh(y + h / 2, d["within_recall"].fillna(0), height=h, label="Within-person CV recall (leaky, easy)", color="#4C78A8")
    ax.barh(y - h / 2, d["lopo_f1"], height=h, label="Cross-person LOPO F1 (honest)", color="#F58518")
    ax.set_yticks(y); ax.set_yticklabels(d["sign"], fontsize=8)
    ax.set_xlim(max(0, d["lopo_f1"].min() - 0.1), 1.005)
    ax.axvline(0.9, ls="--", c="gray", alpha=0.6)
    ax.legend(fontsize=8, loc="lower right"); ax.grid(axis="x", alpha=0.25)
    ax.set_title("Per-sign health")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# =========================================================
# 5. Agreement of each person with the rest of the population
# =========================================================
def agreement_matrix(W, people, classes, fn):
    M = np.full((len(people), len(classes)), np.nan)
    for j, c in enumerate(classes):
        vecs = {p: fn(W[(p, c)]) for p in people if (p, c) in W}
        for i, p in enumerate(people):
            if p not in vecs:
                continue
            others = [v for q, v in vecs.items() if q != p]
            if len(others) < 2:
                continue
            ref = np.mean(others, axis=0)
            v = vecs[p]
            if v.std() < 1e-6 or ref.std() < 1e-6:
                continue
            M[i, j] = np.corrcoef(v, ref)[0, 1]
    return M


def fn_fingers(X):
    return X[:, :5].ravel()


def fn_wrist(X):
    r = np.deg2rad(X[:, 6:7])
    return np.hstack([X[:, 5:6] / 90.0, np.sin(r), np.cos(r)]).ravel()


# =========================================================
# 6. Main
# =========================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="dataset")
    ap.add_argument("--out", default="analysis_out")
    ap.add_argument("--quick", action="store_true", help="skip RandForest, fewer curve repeats")
    ap.add_argument("--drop-flagged", action="store_true", help="drop files that fail HARD QC before modelling")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--perm", type=int, default=0, help="permutation-test shuffles (0 = skip, it is slow)")
    ap.add_argument("--tsne", action="store_true")
    ap.add_argument("--idle-label", default="idle", help="label used for the deployable idle-offset normalisation")
    ap.add_argument("--reserve", default="", help="comma-separated people kept OUT of development (frozen test set)")
    ap.add_argument("--final-eval", action="store_true", help="score the reserved people once with the best dev model")
    ap.add_argument("--exclude", default="", help="comma-separated people to ignore completely")
    ap.add_argument("--holdouts", type=int, default=None, help="people used as held-out in the learning curves")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    out = args.out
    os.makedirs(out, exist_ok=True)
    jobs = args.jobs
    n_hold = args.holdouts or (4 if args.quick else 8)
    reps = 2 if args.quick else 3

    # ---------------- load ----------------
    recs_all = load_all(args.root)
    if not recs_all:
        raise SystemExit(f"No CSVs found under {args.root}/<label>/<person>/")
    excl = {s.strip() for s in args.exclude.split(",") if s.strip()}
    reserve = {s.strip() for s in args.reserve.split(",") if s.strip()}
    recs_all = [r for r in recs_all if r["person"] not in excl]
    attach_provenance(recs_all, args.root)
    dfq_all = run_qc(recs_all)
    reserved_recs = [r for r in recs_all if r["person"] in reserve]
    recs = [r for r in recs_all if r["person"] not in reserve]
    dfq = dfq_all[~dfq_all.person.isin(reserve)].reset_index(drop=True)
    dfq.to_csv(os.path.join(out, "qc_per_file.csv"), index=False)

    # ---------------- 1. data health ----------------
    section(f"1. DATASET HEALTH | files: {len(recs)} | people: {len({r['person'] for r in recs})} | "
            f"signs: {len({r['label'] for r in recs})}")
    if reserve:
        say(f"Reserved (frozen test) people, NOT used in this analysis: {sorted(reserve)} ({len(reserved_recs)} files)")
    n_unusable = sum(not r["usable"] for r in recs)
    n_hard = int(dfq.is_hard.sum())
    n_soft = int((dfq.soft_flags != "").sum())
    say(f"Hard-QC failures: {n_hard} | soft-flagged: {n_soft} | unreadable/bad-shape: {n_unusable}")
    say("Provenance: " + ", ".join(f"{k}={v}" for k, v in dfq.provenance.value_counts().items()))
    if (dfq.provenance == "legacy").all():
        say("  (no dataset/sample_log.csv entries matched: either all data predates collector v2, or paths differ)")
    forced_n = sum(r["forced"] for r in recs)
    if forced_n:
        say(f"  [WARN] {forced_n} files come from sessions where a calibration step was FORCED past its checks.")

    ppl = dfq.groupby("person").agg(
        files=("path", "size"),
        ids=("sid", lambda s: ",".join(sorted(set(s)))),
        legacy_frac=("provenance", lambda s: float((s == "legacy").mean())),
        hard_rate=("is_hard", "mean"),
        jump_rate=("n_jumps", lambda s: float((s.dropna() > MAX_JUMPS_OK).mean())),
    ).reset_index()
    say("\nPer-person QC (sorted by jump_rate):")
    say(table(ppl.sort_values("jump_rate", ascending=False).head(40)))
    multi = ppl[ppl.ids.str.contains(",")]
    if len(multi):
        say(f"\n[WARN] these folders contain files with more than one subject ID (merged people?): {multi.person.tolist()}")
    sid_people = dfq.groupby("sid").person.nunique()
    if (sid_people > 1).any():
        say(f"[WARN] these subject IDs appear under several folders: {sid_people[sid_people > 1].index.tolist()}")

    prov = dfq.groupby("provenance").agg(files=("path", "size"), hard=("is_hard", "mean"),
                                         jump_gt3=("n_jumps", lambda s: float((s.dropna() > MAX_JUMPS_OK).mean())))
    say("\nQC by provenance (legacy files vs collector-v2 files):")
    say(table(prov.reset_index()))

    _, peaks = plot_person_qc(dfq, os.path.join(out, "person_qc_overview.png"))

    # ---------------- build modelling set ----------------
    use = [r for r in recs if r["usable"] and not (args.drop_flagged and r["hard"])]
    if args.drop_flagged:
        say(f"\n--drop-flagged: modelling with {len(use)} clean files (dropped {len(recs) - len(use)})")
    y = np.array([r["label"] for r in use], dtype=str)
    groups = np.array([r["person"] for r in use], dtype=str)
    paths = np.array([r["path"] for r in use])
    people = sorted(set(groups))
    classes = sorted(set(y))
    ct = pd.crosstab(groups, y)
    ct.to_csv(os.path.join(out, "coverage_person_x_sign.csv"))
    plot_heat(ct.to_numpy().astype(float), list(ct.index), list(ct.columns), "Files per person x sign",
              os.path.join(out, "coverage_heatmap.png"), vmin=0, vmax=float(ct.to_numpy().max()),
              cmap="Blues", annotate="all", fmt="{:.0f}", fs=5)
    median_cell = float(np.median(ct.to_numpy()))
    off = [(p, c, int(ct.loc[p, c])) for p in ct.index for c in ct.columns if ct.loc[p, c] != median_cell]
    if off:
        say(f"\nCells that differ from the typical {median_cell:.0f} files: " +
            ", ".join(f"{p}/{c}={n}" for p, c, n in off[:25]) + (" ..." if len(off) > 25 else ""))
    cls_people = (ct > 0).sum(0)
    thin = cls_people[cls_people < len(people)]
    if len(thin):
        say(f"[NOTE] signs not recorded by every person (kept; LOPO handles it): {thin.to_dict()}")
    if len(people) < 3 or len(classes) < 2:
        raise SystemExit("Need >= 3 people and >= 2 signs for this analysis.")
    chance = 1.0 / len(classes)

    X = np.vstack([extract_features(r["X"]) for r in use])
    W = {}
    for p in people:
        for c in classes:
            sel = [r["X"] for r in use if r["person"] == p and r["label"] == c]
            if sel:
                W[(p, c)] = np.mean(sel, axis=0)

    # ---------------- 2. within-person ----------------
    section("2. WITHIN-PERSON REPEATABILITY (leaky by design: consecutive takes look alike)")
    inner = 1 if jobs > 1 else -1
    models = make_models(inner_jobs=inner, quick=args.quick)
    within_rows, within_recall = [], {c: [] for c in classes}
    for p in people:
        m = groups == p
        pred = stratified_cv(models["LogReg"], X[m], y[m])
        if pred is None:
            continue
        within_rows.append({"person": p, "acc": accuracy_score(y[m], pred),
                            "macroF1": f1_score(y[m], pred, average="macro")})
        for c in classes:
            mc = y[m] == c
            if mc.sum():
                within_recall[c].append(float(np.mean(pred[mc] == c)))
    dfw = pd.DataFrame(within_rows)
    say(f"Mean within-person macro-F1 (LogReg, 5-fold): {dfw.macroF1.mean():.3f}  "
        f"(min {dfw.macroF1.min():.3f} for {dfw.loc[dfw.macroF1.idxmin(), 'person']})")

    # ---------------- 3. LOPO ----------------
    section("3. CROSS-PERSON TRANSFER (leave-one-person-out = the honest number)")
    preds, rows = {}, []
    pooled = stratified_cv(models["LogReg"], X, y)
    pooled_acc = accuracy_score(y, pooled) if pooled is not None else np.nan
    for name, model in models.items():
        pr = lopo(model, X, y, groups, jobs)
        preds[name] = pr
        pt = person_table(y, pr, groups)
        rows.append({"model": name, "LOPO_acc": accuracy_score(y, pr), "LOPO_macroF1": f1_score(y, pr, average="macro"),
                     "per_person_mean": pt.acc.mean(), "per_person_min": pt.acc.min(), "per_person_std": pt.acc.std()})
    say(table(pd.DataFrame(rows)))
    say(f"\nPooled random 5-fold (LogReg, leaks the person): acc={pooled_acc:.3f}")
    best_name = max((n for n in models if "dummy" not in n), key=lambda n: f1_score(y, preds[n], average="macro"))
    best_pred = preds[best_name]
    pt = person_table(y, best_pred, groups)
    lo, hi = boot_ci(pt.acc.values)
    gap = (pooled_acc - pt.acc.mean()) if not np.isnan(pooled_acc) else np.nan
    say(f"\nBest model: {best_name}")
    say(f"  mean per-person accuracy {pt.acc.mean():.3f}  (95% CI over people [{lo:.3f}, {hi:.3f}])")
    say(f"  worst person: {pt.loc[pt.acc.idxmin(), 'person']} = {pt.acc.min():.3f} | "
        f"best: {pt.loc[pt.acc.idxmax(), 'person']} = {pt.acc.max():.3f}")
    say(f"  pooled-CV minus LOPO gap: {gap * 100:.1f} percentage points (person dependence)")
    pt = pt.merge(ppl[["person", "legacy_frac", "jump_rate", "hard_rate"]], on="person", how="left")
    pt["mean_peak_bend"] = pt.person.map(peaks.mean(axis=1))
    pt.sort_values("acc").to_csv(os.path.join(out, "person_summary.csv"), index=False)
    say("\nPeople ranked from hardest to easiest:")
    say(table(pt.sort_values("acc").head(12)))
    plot_person_accuracy(pt, (lo, hi), os.path.join(out, "person_accuracy.png"),
                         set(ppl.loc[ppl.legacy_frac > 0, "person"]))

    if len(pt) >= 6:
        rho, pv = spearmanr(pt["mean_peak_bend"], pt["acc"])
        say(f"\nDoes calibration range explain accuracy? Spearman(mean peak bend, person accuracy) = {rho:.2f} (p={pv:.2f})")
        rho2, pv2 = spearmanr(pt["jump_rate"], pt["acc"])
        say(f"Does glitchiness explain accuracy?       Spearman(jump rate, person accuracy)      = {rho2:.2f} (p={pv2:.2f})")

    # normalisation variants
    say("\nNormalisation variants (LogReg LOPO macro-F1):")
    f_raw = f1_score(y, preds["LogReg"], average="macro")
    f_orc = f1_score(y, lopo(models["LogReg"], person_normalize(X, groups), y, groups, jobs), average="macro")
    say(f"  raw features                           : {f_raw:.3f}")
    say(f"  person z-score (ORACLE, not deployable): {f_orc:.3f}")
    Xi = idle_offset_normalize(X, y, groups, args.idle_label)
    f_idle = None
    if Xi is None:
        say(f"  idle-offset (needs '{args.idle_label}' for every person): skipped")
    else:
        f_idle = f1_score(y, lopo(models["LogReg"], Xi, y, groups, jobs), average="macro")
        say(f"  idle-offset (deployable, 1 short enrolment): {f_idle:.3f}")

    if args.perm > 0:
        rng = np.random.default_rng(args.seed)
        null = []
        for _ in range(args.perm):
            yp = y.copy()
            for p in people:
                idx = np.where(groups == p)[0]
                yp[idx] = rng.permutation(y[idx])
            null.append(f1_score(yp, lopo(models["LogReg"], X, yp, groups, jobs), average="macro"))
        pval = (np.sum(np.array(null) >= f_raw) + 1) / (len(null) + 1)
        say(f"\nPermutation test: real {f_raw:.3f} vs shuffled {np.mean(null):.3f}+/-{np.std(null):.3f}; "
            f"p = {pval:.4f} (smallest possible with {args.perm} shuffles = {1 / (args.perm + 1):.4f})")

    plot_confusion(y, best_pred, classes, f"{best_name}: cross-person confusion (LOPO)",
                   os.path.join(out, "confusion_lopo.png"))

    # ---------------- 4. per sign ----------------
    section("4. PER-SIGN HEALTH AND CONFUSIONS")
    rep = classification_report(y, best_pred, labels=classes, output_dict=True, zero_division=0)
    sign_rows = []
    for c in classes:
        sign_rows.append({"sign": c, "files": int((y == c).sum()), "lopo_precision": rep[c]["precision"],
                          "lopo_recall": rep[c]["recall"], "lopo_f1": rep[c]["f1-score"],
                          "within_recall": float(np.mean(within_recall[c])) if within_recall[c] else np.nan})
    dfs = pd.DataFrame(sign_rows).sort_values("lopo_f1")
    dfs.to_csv(os.path.join(out, "sign_summary.csv"), index=False)
    say(table(dfs))
    plot_sign_summary(dfs, os.path.join(out, "sign_summary.png"))
    conf = top_confusions(y, best_pred, groups)
    conf.to_csv(os.path.join(out, "top_confusions.csv"), index=False)
    say("\nTop cross-person confusions (and WHO causes them):")
    say(table(conf, 2))

    recall_pm = np.full((len(people), len(classes)), np.nan)
    for i, p in enumerate(people):
        for j, c in enumerate(classes):
            m = (groups == p) & (y == c)
            if m.sum():
                recall_pm[i, j] = np.mean(best_pred[m] == c)
    plot_heat(recall_pm, people, classes, "LOPO recall per person x sign (numbers shown where < 0.8)",
              os.path.join(out, "person_x_sign_recall.png"), vmin=0, vmax=1, cmap="RdYlGn", thresh=0.8)
    bad_cells = [(people[i], classes[j], recall_pm[i, j]) for i in range(len(people)) for j in range(len(classes))
                 if not np.isnan(recall_pm[i, j]) and recall_pm[i, j] < 0.7]
    say(f"\nPerson x sign cells with recall < 0.7: {len(bad_cells)}")
    for p, c, v in sorted(bad_cells, key=lambda t: t[2])[:15]:
        say(f"  {p:>12} / {c:<14} recall {v:.2f}")

    pd.DataFrame({"path": paths, "person": groups, "true": y, "pred": best_pred}).to_csv(
        os.path.join(out, "lopo_predictions.csv"), index=False)

    # ---------------- 5. who signs differently ----------------
    section("5. WHO SIGNS DIFFERENTLY? (each person's mean waveform vs everyone else's)")
    Mf = agreement_matrix(W, people, classes, fn_fingers)
    Mw = agreement_matrix(W, people, classes, fn_wrist)
    plot_heat(Mf, people, classes, "Finger-waveform correlation with the other people (numbers where < 0.5)",
              os.path.join(out, "agreement_fingers.png"), vmin=-0.2, vmax=1, cmap="RdYlGn", thresh=0.5)
    plot_heat(Mw, people, classes, "Wrist-waveform correlation with the other people (numbers where < 0.5)",
              os.path.join(out, "agreement_wrist.png"), vmin=-0.2, vmax=1, cmap="RdYlGn", thresh=0.5)
    ag = pd.DataFrame({"person": people, "finger_agreement": np.nanmean(Mf, axis=1),
                       "wrist_agreement": np.nanmean(Mw, axis=1)}).sort_values("finger_agreement")
    ag.to_csv(os.path.join(out, "person_agreement.csv"), index=False)
    say("Lowest-agreement people (mean over signs):")
    say(table(ag.head(8)))
    sg = pd.DataFrame({"sign": classes, "finger_agreement": np.nanmean(Mf, axis=0),
                       "wrist_agreement": np.nanmean(Mw, axis=0)}).sort_values("finger_agreement")
    say("\nSigns that people perform most differently from each other (finger waveform):")
    say(table(sg.head(8)))

    # person-level outliers in feature space
    Xs = StandardScaler().fit_transform(X)
    pv = np.full((len(people), len(classes), Xs.shape[1]), np.nan)
    for i, p in enumerate(people):
        for j, c in enumerate(classes):
            m = (groups == p) & (y == c)
            if m.sum():
                pv[i, j] = Xs[m].mean(0)
    pvec = np.nanmean(pv, axis=1)
    dist = np.linalg.norm(pvec - np.nanmedian(pvec, axis=0), axis=1)
    z = (dist - dist.mean()) / (dist.std() + 1e-9)
    outl = pd.DataFrame({"person": people, "distance": dist, "z": z}).sort_values("z", ascending=False)
    say("\nFeature-space outlier people (distance of the person's average sign profile from the group median):")
    say(table(outl.head(6)))

    # identity leakage
    pid = stratified_cv(models["LogReg"], X, groups)
    if pid is not None:
        say(f"\nPerson-ID accuracy from features: {accuracy_score(groups, pid):.2f} (chance {1 / len(people):.2f}). "
            "High = features carry hand-size / glove-fit / style signature, which is exactly what more PEOPLE must average out.")

    # ---------------- 6. plots ----------------
    plot_waveform_grid(W, people, classes, os.path.join(out, "sign_waveforms_all_people.png"))
    plot_pca(X, y, groups, os.path.join(out, "pca_sign_vs_person.png"))
    if args.tsne:
        plot_tsne(X, y, groups, os.path.join(out, "tsne_sign_vs_person.png"), args.seed)

    # ---------------- 7. learning curves ----------------
    section("6. DO MORE PEOPLE / MORE REPETITIONS HELP?")
    lc = models["LogReg"]
    n_other = len(people) - 1
    ks = sorted({k for k in [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 28, 32, 40, 48] if k < n_other} | {n_other})
    kx, km, ks_std = people_curve(lc, X, y, groups, ks, n_hold, reps, args.seed, jobs)
    targets = sorted({n_other, 40, 60, 100})
    proj = project_curve(kx, km, targets)
    say("People in training -> macro-F1 on an unseen person:")
    say("  " + "  ".join(f"{int(k)}p:{m:.3f}" for k, m in zip(kx, km)))
    plot_curve(kx, km, ks_std, "Number of people in TRAINING", "More people: does it still help?",
               os.path.join(out, "learning_curve_people.png"), chance, proj)
    gain_last = None
    if len(km) >= 3:
        gain_last = (km[-1] - km[-3]) * 100
        say(f"  gain over the last two steps ({int(kx[-3])} -> {int(kx[-1])} people): {gain_last:+.2f} percentage points")
    if proj:
        say("  ROUGH projection (optimistic, assumes new people look like the old ones): " +
            "  ".join(f"{t}p:{v:.3f}" for t, v in proj.items()))

    ns_all = [1, 2, 3, 4, 5, 6, 8, 10]
    med_cell = int(np.median(ct.to_numpy()))
    ns = [n for n in ns_all if n <= max(1, med_cell)]
    nx, nm, ns_std = samples_curve(lc, X, y, groups, ns, n_hold, reps, args.seed, jobs)
    say("\nRepetitions per sign per training person -> macro-F1 on an unseen person:")
    say("  " + "  ".join(f"{int(n)}rep:{m:.3f}" for n, m in zip(nx, nm)))
    plot_curve(nx, nm, ns_std, "Repetitions per sign per training person", "More repetitions: does it still help?",
               os.path.join(out, "learning_curve_reps.png"), chance)
    reps_needed = next((int(n) for n, m in zip(nx, nm) if m >= nm[-1] - 0.005), int(nx[-1]))
    say(f"  -> within 0.5 pp of the best value from {reps_needed} repetition(s) per sign per person onward")

    # ---------------- 8. optional frozen final evaluation ----------------
    if args.final_eval:
        section("7. FINAL EVALUATION on reserved people (run this ONCE, do not tune on it)")
        ru = [r for r in reserved_recs if r["usable"]]
        if not ru:
            say("No reserved files found: check --reserve spelling.")
        else:
            Xr = np.vstack([extract_features(r["X"]) for r in ru])
            yr = np.array([r["label"] for r in ru], dtype=str)
            gr = np.array([r["person"] for r in ru], dtype=str)
            pr = clone(models[best_name]).fit(X, y).predict(Xr)
            say(f"Model: {best_name} trained on {len(people)} dev people, tested on {len(set(gr))} reserved people "
                f"({len(ru)} files)")
            say(f"  accuracy {accuracy_score(yr, pr):.3f} | macro-F1 {f1_score(yr, pr, average='macro'):.3f}")
            say(table(person_table(yr, pr, gr)))
    elif reserve:
        say(f"\n(reserved people untouched; run with --final-eval ONCE when the model is frozen)")

    # ---------------- 9. verdict + recommendations ----------------
    section("VERDICT AND WHAT TO DO NEXT")
    ci_half = (hi - lo) / 2
    say(f"1. Cross-person performance: {pt.acc.mean():.1%} mean per-person accuracy "
        f"(95% CI {lo:.1%} to {hi:.1%}), worst person {pt.acc.min():.1%}, chance {chance:.1%}.")
    if pt.acc.min() < 0.90:
        w = pt.sort_values("acc").head(3).person.tolist()
        say(f"   -> some people are clearly harder ({', '.join(w)}). Look at person_qc_overview.png and "
            f"person_x_sign_recall.png before blaming the model: calibration or sensor glitches are the usual cause.")
    flagged_people = ppl[ppl.jump_rate > 0.3].person.tolist()
    if flagged_people:
        say(f"2. DATA QUALITY: {len(flagged_people)} people have >30% of files with more than {MAX_JUMPS_OK} glitch frames "
            f"({', '.join(flagged_people[:8])}). A {JUMP_PCT:.0f}% finger jump in 20 ms is not physical. Find out whether those "
            f"were recorded with older firmware/collector, then re-record or exclude them. Compare accuracy with and without "
            f"them (--drop-flagged) before deciding.")
    else:
        say("2. DATA QUALITY: no person has a high glitch rate. Good.")
    if prov.shape[0] > 1 and "legacy" in prov.index:
        say(f"   Legacy files: {prov.loc['legacy', 'files']:.0f}. Mixed old/new collection is a confound "
            f"(person x firmware x calibration). Record every NEW person with collector v2 only.")
    weak = dfs[dfs.lopo_f1 < 0.90].sign.tolist()
    if weak:
        say(f"3. WEAK SIGNS (LOPO F1 < 0.90): {', '.join(weak)}. See top_confusions.csv for the partner sign and "
            f"who causes the confusion; for a sign pair this is usually a hardware limit (hand position/face/second hand "
            f"is not seen by the glove) rather than a data-quantity problem.")
    else:
        say("3. All signs are above 0.90 F1 across people.")
    if ci_half > 0.01 or pt.acc.std() > 0.03:
        say(f"4. PEOPLE: the estimate is still uncertain (CI half-width {ci_half * 100:.1f} pp, person std "
            f"{pt.acc.std() * 100:.1f} pp). More people are worth it, mainly to measure and shrink the worst-case tail.")
    else:
        say(f"4. PEOPLE: the estimate is stable (CI half-width {ci_half * 100:.1f} pp). More of the same people add little; "
            f"spend the effort on harder conditions (see below).")
    if gain_last is not None:
        say(f"   Curve: last two steps gave {gain_last:+.2f} pp. " +
            ("Still rising: keep adding people." if gain_last > 0.5 else "Flattening: returns are diminishing."))
    say(f"5. REPETITIONS: ~{reps_needed} per sign per person already gives nearly all the benefit for cross-person "
        f"transfer. Extra people beat extra repetitions; consider 5-6 reps/sign for the new people and use the saved time "
        f"for more people or more signs.")
    if f_idle is not None:
        say(f"6. NORMALISATION: raw {f_raw:.3f} | oracle {f_orc:.3f} | deployable idle-offset {f_idle:.3f}. "
            f"Use only the raw or idle-offset number in any claim; the oracle needs data you will not have at run time.")
    else:
        say(f"6. NORMALISATION: raw {f_raw:.3f} | oracle {f_orc:.3f}. The oracle is an upper bound, not a deployable result.")
    say("7. PROTOCOL for the next 20 people:")
    say("   a. Freeze a test set: pick ~8-10 of the new people now (--reserve), never look at them while developing.")
    say("   b. Add columns to subjects.csv: hand length/glove size, dominant hand, experience with NSL; then check accuracy by group.")
    say("   c. Record at least a few people on a SECOND day (re-wear + recalibrate): this measures session drift, which LOPO alone does not.")
    say("   d. Add continuous/unsegmented recordings (sign + idle + transitions) and a few out-of-vocabulary gestures, because a 3 s")
    say("      pre-segmented closed-set test says nothing about false triggers at run time.")
    say("   e. Compare a small 1D-CNN/GRU on the raw 150x13 window against these handcrafted features using the SAME leave-person-out split.")
    say("   f. Report the number as 'mean +/- CI over N unseen people', never the pooled random-CV figure.")

    with open(os.path.join(out, "REPORT.md"), "w", encoding="utf-8") as f:
        f.write("```\n" + "\n".join(REPORT) + "\n```\n")
    say(f"\nSaved plots, CSVs and REPORT.md to ./{out}/")
    for fn in sorted(os.listdir(out)):
        say(f"  - {out}/{fn}")


if __name__ == "__main__":
    main()