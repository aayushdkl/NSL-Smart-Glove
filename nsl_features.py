#!/usr/bin/env python3
"""Shared preprocessing & feature extraction for NSL glove (train + live inference)."""
import os
import glob
import numpy as np
import pandas as pd

EXPECTED_FRAMES = 150
COLS = [
    "pinky", "ring", "middle", "index", "thumb",
    "pitch", "roll", "wax", "way", "waz", "wgx", "wgy", "wgz",
]


def despike_fingers(X, jump_thresh=35.0):
    """
    Clean sudden angle-wrap / I2C spikes on the 5 finger channels without blurring real bends.
    1) 3-frame rolling median kills single-frame glitches.
    2) Repairs wrap plateaus that jump up > jump_thresh and drop back down < -jump_thresh.
    """
    Xc = X.copy().astype(np.float64)
    T = Xc.shape[0]
    if T < 5:
        return Xc

    for c in range(5):
        col = Xc[:, c].copy()
        # 1) 3-frame median filter for single-frame spikes
        med = col.copy()
        med[1:-1] = np.median(np.stack([col[:-2], col[1:-1], col[2:]], axis=0), axis=0)
        col = med

        # 2) Detect sudden positive jump -> plateau -> sudden negative jump
        diffs = np.diff(col)
        up_idx = np.where(diffs > jump_thresh)[0]
        down_idx = np.where(diffs < -jump_thresh)[0]
        used_until = -1
        for u in up_idx:
            if u <= used_until:
                continue
            later_downs = down_idx[down_idx > u]
            if len(later_downs) > 0:
                d = int(later_downs[0])
                if (d - u) <= int(0.6 * T):
                    start_val = col[u]
                    end_val = col[min(d + 1, T - 1)]
                    col[u + 1 : d + 1] = np.linspace(start_val, end_val, d - u)
                    used_until = d
        Xc[:, c] = col
    return Xc


def extract_features(X, despike=False):
    """
    Convert a (150, 13) sensor recording into a fixed-length feature vector (164 features).
    Includes finger bends, inter-finger relative contrast (offset-invariant),
    circular sin/cos wrist roll, wrist pitch/accel/gyro, and 5-segment temporal shape.
    """
    if despike:
        X = despike_fingers(X)

    fing = X[:, :5]
    fing_rel = fing - fing.mean(axis=1, keepdims=True)
    pitch = X[:, 5:6]
    roll_rad = np.deg2rad(X[:, 6])
    acc = X[:, 7:10]
    amag = np.linalg.norm(acc, axis=1, keepdims=True)
    gyr = X[:, 10:13]
    gmag = np.linalg.norm(gyr, axis=1, keepdims=True)

    pose = np.hstack([
        fing, pitch, np.sin(roll_rad)[:, None], np.cos(roll_rad)[:, None], acc
    ])

    dfing = np.abs(np.diff(fing, axis=0))
    dpitch = np.abs(np.diff(pitch, axis=0))

    feats = [
        pose.mean(0),
        pose.std(0),
        pose.min(0),
        pose.max(0),
        np.percentile(pose, 90, axis=0) - np.percentile(pose, 10, axis=0),
        pose[:20].mean(0),                                                    # start baseline (0.4s)
        pose[-30:].mean(0),                                                   # end hold (0.6s)
        np.concatenate([s.mean(0) for s in np.array_split(pose[:, :8], 5)]),  # 5-segment shape
        fing_rel.mean(0),
        fing_rel.max(0),
        fing_rel.min(0),
        fing_rel[-30:].mean(0),
        np.abs(gyr).mean(0),
        np.abs(gyr).max(0),
        gyr.std(0),
        [gmag.mean(), gmag.max(), gmag.std(), amag.mean(), amag.std(), amag.max()],
        dfing.sum(0),
        dfing.max(0),
        [dpitch.sum(), dpitch.max()],
    ]
    return np.nan_to_num(np.concatenate([np.ravel(a) for a in feats])).astype(np.float64)


def load_dataset(root="dataset"):
    """Load all valid 150x13 CSVs from dataset/<label>/<person>/*.csv."""
    seqs, labels, groups, paths = [], [], [], []
    for path in sorted(glob.glob(os.path.join(root, "*", "*", "*.csv"))):
        parts = path.split(os.sep)
        label, person = parts[-3], parts[-2]
        try:
            df = pd.read_csv(path)
            X = df[COLS].to_numpy(dtype=np.float64)
            if X.shape != (EXPECTED_FRAMES, len(COLS)) or not np.isfinite(X).all():
                continue
        except Exception:
            continue
        seqs.append(X)
        labels.append(label)
        groups.append(person)
        paths.append(path)
    return (
        np.asarray(seqs, dtype=np.float64),
        np.asarray(labels, dtype=object),
        np.asarray(groups, dtype=object),
        paths,
    )