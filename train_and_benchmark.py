#!/usr/bin/env python3
"""
NSL Glove Model Benchmark & Export (strict Leave-One-Person-Out evaluation).

Usage:
    python3 train_and_benchmark.py
    python3 train_and_benchmark.py --no-torch    # skip PyTorch 1D-CNN even if installed
"""
import os
import time
import json
import argparse
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC

from nsl_features import COLS, EXPECTED_FRAMES, despike_fingers, extract_features, load_dataset

warnings.filterwarnings("ignore", category=UserWarning)


def build_tabular_models():
    lr_05 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000, C=0.5))
    lr_10 = make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000, C=1.0))
    svm_rbf = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=3.0, gamma="scale", probability=True, random_state=0))
    mlp = make_pipeline(
        StandardScaler(),
        MLPClassifier(hidden_layer_sizes=(128, 64), alpha=0.05, max_iter=500, random_state=0),
    )
    rf = RandomForestClassifier(n_estimators=300, random_state=0, n_jobs=-1)
    et = ExtraTreesClassifier(n_estimators=300, random_state=0, n_jobs=-1)

    ensemble = VotingClassifier(
        estimators=[
            ("lr", make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000, C=0.5))),
            ("svm", make_pipeline(StandardScaler(), SVC(kernel="rbf", C=3.0, gamma="scale", probability=True, random_state=0))),
            ("mlp", make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(128, 64), alpha=0.05, max_iter=500, random_state=0))),
        ],
        voting="soft",
        weights=[2, 1, 1],
    )

    models = {
        "LogReg(C=0.5)": lr_05,
        "LogReg(C=1.0)": lr_10,
        "RBF-SVM": svm_rbf,
        "MLP(128,64)": mlp,
        "RandForest": rf,
        "ExtraTrees": et,
        "SoftVote(LR+SVM+MLP)": ensemble,
    }

    try:
        from lightgbm import LGBMClassifier
        models["LightGBM"] = LGBMClassifier(
            n_estimators=250, learning_rate=0.05, num_leaves=31,
            subsample_for_bin=2000, random_state=0, n_jobs=-1, verbose=-1
        )
    except ImportError:
        pass

    return models


def eval_lopo_tabular(model, X, y, groups):
    pred = np.empty(len(y), dtype=object)
    latencies_ms = []
    for tr, te in LeaveOneGroupOut().split(X, y, groups):
        m = clone(model).fit(X[tr], y[tr])
        t0 = time.perf_counter()
        pred[te] = m.predict(X[te])
        latencies_ms.append((time.perf_counter() - t0) * 1000.0 / len(te))

    acc = accuracy_score(y, pred)
    f1 = f1_score(y, pred, average="macro")
    per_person = {p: accuracy_score(y[groups == p], pred[groups == p]) for p in sorted(set(groups))}
    return pred, acc, f1, min(per_person.values()), float(np.mean(latencies_ms)), per_person


def seq_to_tensor_channels(seqs, despike=False):
    out = []
    for X in seqs:
        Xc = despike_fingers(X) if despike else X
        roll_rad = np.deg2rad(Xc[:, 6:7])
        arr = np.hstack([Xc[:, :6], np.sin(roll_rad), np.cos(roll_rad), Xc[:, 7:13]])
        out.append(arr.T)
    return np.asarray(out, dtype=np.float32)


def eval_lopo_cnn(seqs, y, groups, despike=False, epochs=45):
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(0)
    np.random.seed(0)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    le = LabelEncoder()
    y_int = le.fit_transform(y)
    n_classes = len(le.classes_)
    X_all = seq_to_tensor_channels(seqs, despike=despike)

    class GloveCNN(nn.Module):
        def __init__(self, in_ch, n_cls):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv1d(in_ch, 48, kernel_size=7, padding=3),
                nn.BatchNorm1d(48), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(48, 96, kernel_size=5, padding=2),
                nn.BatchNorm1d(96), nn.ReLU(), nn.MaxPool1d(2),
                nn.Conv1d(96, 128, kernel_size=3, padding=1),
                nn.BatchNorm1d(128), nn.ReLU(),
            )
            self.head = nn.Sequential(
                nn.Dropout(0.35),
                nn.Linear(256, 96),
                nn.ReLU(),
                nn.Dropout(0.25),
                nn.Linear(96, n_cls),
            )

        def forward(self, x):
            h = self.net(x)
            pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=1)
            return self.head(pooled)

    pred_int = np.empty(len(y_int), dtype=int)
    latencies_ms = []
    for tr, te in LeaveOneGroupOut().split(X_all, y_int, groups):
        mu = X_all[tr].mean(axis=(0, 2), keepdims=True)
        sd = X_all[tr].std(axis=(0, 2), keepdims=True) + 1e-6
        Xtr = (X_all[tr] - mu) / sd
        Xte = (X_all[te] - mu) / sd

        ds = TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(y_int[tr]).long())
        dl = DataLoader(ds, batch_size=32, shuffle=True)

        model = GloveCNN(X_all.shape[1], n_classes).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)

        model.train()
        for _ in range(epochs):
            for xb, yb in dl:
                xb, yb = xb.to(device), yb.to(device)
                xb = xb + 0.03 * torch.randn_like(xb)
                opt.zero_grad()
                loss_fn(model(xb), yb).backward()
                opt.step()
            sched.step()

        model.eval()
        with torch.no_grad():
            t0 = time.perf_counter()
            logits = model(torch.from_numpy(Xte).to(device))
            pred_int[te] = logits.argmax(dim=1).cpu().numpy()
            latencies_ms.append((time.perf_counter() - t0) * 1000.0 / len(te))

    pred = le.inverse_transform(pred_int)
    acc = accuracy_score(y, pred)
    f1 = f1_score(y, pred, average="macro")
    per_person = {p: accuracy_score(y[groups == p], pred[groups == p]) for p in sorted(set(groups))}
    return pred, acc, f1, min(per_person.values()), float(np.mean(latencies_ms)), per_person


def plot_cm(y, pred, classes, title, path):
    n = len(classes)
    cm = confusion_matrix(y, pred, labels=classes)
    cmn = cm / cm.sum(1, keepdims=True).clip(min=1)
    size = max(8.0, min(16.0, 2.5 + 0.55 * n))
    fig, ax = plt.subplots(figsize=(size, size))
    ax.imshow(cmn, vmin=0, vmax=1, cmap="Blues")
    for i in range(n):
        for j in range(n):
            if cm[i, j] > 0:
                ax.text(j, i, f"{cm[i, j]}", ha="center", va="center", fontsize=7,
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="dataset")
    ap.add_argument("--out", default="models")
    ap.add_argument("--no-torch", action="store_true", help="skip PyTorch 1D-CNN benchmark")
    ap.add_argument("--cnn-epochs", type=int, default=45)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    seqs, y, groups, _ = load_dataset(args.root)
    if len(seqs) == 0:
        raise SystemExit(f"No valid 150x13 CSV files found in {args.root}/")

    people = sorted(set(groups))
    classes = sorted(set(y))
    print("=" * 78)
    print(f"LOADED {len(seqs)} recordings | {len(classes)} signs | {len(people)} people ({', '.join(people)})")
    print("=" * 78)

    # 1. Raw vs Despiked A/B check
    print("\n[Step 1] Extracting features (raw vs despiked)...")
    X_raw = np.vstack([extract_features(s, despike=False) for s in seqs])
    X_dsp = np.vstack([extract_features(s, despike=True) for s in seqs])
    print(f"Feature vector size: {X_raw.shape[1]} features per 3s window")

    probe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=4000, C=0.5))
    _, acc_r, f1_r, min_r, _, _ = eval_lopo_tabular(probe, X_raw, y, groups)
    _, acc_d, f1_d, min_d, _, _ = eval_lopo_tabular(probe, X_dsp, y, groups)
    print(f"  Raw features      -> LOPO acc={acc_r:.4f} | macro-F1={f1_r:.4f} | worst-person={min_r:.4f}")
    print(f"  Despiked features -> LOPO acc={acc_d:.4f} | macro-F1={f1_d:.4f} | worst-person={min_d:.4f}")

    use_despike = f1_d >= f1_r
    X_use = X_dsp if use_despike else X_raw
    print(f"  -> Selected preprocessing: {'DESPIKED' if use_despike else 'RAW'}")

    # 2. Full LOPO model benchmark
    print("\n" + "=" * 78)
    print(f"[Step 2] STRICT {len(people)}-FOLD LEAVE-ONE-PERSON-OUT BENCHMARK")
    print("=" * 78)
    models = build_tabular_models()
    results = []
    preds_map = {}
    per_person_map = {}

    for name, model in models.items():
        pred, acc, f1, min_p, ms, pp = eval_lopo_tabular(model, X_use, y, groups)
        preds_map[name] = pred
        per_person_map[name] = pp
        results.append({
            "model": name, "lopo_acc": acc, "lopo_macroF1": f1,
            "worst_person": min_p, "ms_per_pred": ms, "exportable": True,
        })
        print(f"  {name:<22} | acc={acc:.4f} | macroF1={f1:.4f} | worst_person={min_p:.4f} | {ms:.2f} ms/pred")

    if not args.no_torch:
        try:
            import torch  # noqa: F401
            print("  Running PyTorch 1D-CNN (14ch x 150)...")
            pred, acc, f1, min_p, ms, pp = eval_lopo_cnn(
                seqs, y, groups, despike=use_despike, epochs=args.cnn_epochs
            )
            preds_map["PyTorch 1D-CNN"] = pred
            per_person_map["PyTorch 1D-CNN"] = pp
            results.append({
                "model": "PyTorch 1D-CNN", "lopo_acc": acc, "lopo_macroF1": f1,
                "worst_person": min_p, "ms_per_pred": ms, "exportable": False,
            })
            print(f"  {'PyTorch 1D-CNN':<22} | acc={acc:.4f} | macroF1={f1:.4f} | worst_person={min_p:.4f} | {ms:.2f} ms/pred")
        except ImportError:
            print("  [info] PyTorch not installed — skipped 1D-CNN benchmark.")

    df_res = pd.DataFrame(results).sort_values("lopo_macroF1", ascending=False)
    print("\nSummary Ranking:")
    print(df_res.drop(columns=["exportable"]).round(4).to_string(index=False))
    df_res.to_csv(os.path.join(args.out, "benchmark_results.csv"), index=False)

    best_row = df_res[df_res["exportable"]].iloc[0]
    best_name = best_row["model"]
    best_pred = preds_map[best_name]
    best_pp = per_person_map[best_name]

    print("\n" + "=" * 78)
    print(f"BEST LIVE MODEL: {best_name} (LOPO macro-F1 = {best_row['lopo_macroF1']:.4f})")
    print("=" * 78)
    print("Per-person unseen accuracy:")
    for p, score in sorted(best_pp.items()):
        print(f"  {p:>12}: {score:.4f}")

    print("\nLowest-recall signs (LOPO):")
    recalls = [(np.mean(best_pred[y == c] == c), c) for c in classes]
    for r, c in sorted(recalls)[:6]:
        print(f"  {c:>14}: {r:.3f}")

    plot_cm(
        y, best_pred, classes,
        f"{best_name} — {len(people)}-Person LOPO (macro-F1={best_row['lopo_macroF1']:.3f})",
        os.path.join(args.out, "best_model_lopo_cm.png"),
    )

    # 3. Fit winner on ALL subjects and export bundle
    print(f"\n[Step 3] Fitting {best_name} on all {len(seqs)} recordings and exporting...")
    final_model = clone(models[best_name]).fit(X_use, y)

    bundle = {
        "model": final_model,
        "model_name": best_name,
        "classes": classes,
        "cols": COLS,
        "expected_frames": EXPECTED_FRAMES,
        "despike": bool(use_despike),
        "lopo_acc": float(best_row["lopo_acc"]),
        "lopo_macro_f1": float(best_row["lopo_macroF1"]),
        "people_trained": people,
        "n_samples": int(len(seqs)),
    }
    model_path = os.path.join(args.out, "nsl_model.joblib")
    joblib.dump(bundle, model_path)

    meta_path = os.path.join(args.out, "nsl_model_meta.json")
    with open(meta_path, "w") as f:
        json.dump({k: v for k, v in bundle.items() if k != "model"}, f, indent=2)

    print(f"Saved live model bundle -> {model_path}")
    print(f"Saved model metadata    -> {meta_path}")
    print(f"Saved confusion matrix  -> {os.path.join(args.out, 'best_model_lopo_cm.png')}")


if __name__ == "__main__":
    main()