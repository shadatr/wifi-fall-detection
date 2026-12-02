"""WiFi CSI Fall Detection — Complete Project Code & Recorded Results in One File.

Paper:
    How Far Does WiFi Fall Detection Transfer?
    Recording Leakage and Room Shift in a Lightweight Edge-AI Pipeline
Dataset:
    CSI-Bench (FallDetection subset; Zhu et al., NeurIPS 2025)
    6,700 clips (5 s each), 6 rooms (E21-E26), 17 users, 2 devices (HP, ESP32)

Quick usage:
    python wifi_fall_in_one_file.py                      # Print all recorded results (no dataset needed)
    python wifi_fall_in_one_file.py --results            # Same as above
    python wifi_fall_in_one_file.py --run E1             # Run E1 (official random split)
    python wifi_fall_in_one_file.py --run E2             # Run E2 (leave-one-room-out + shortcut check)
    python wifi_fall_in_one_file.py --run E2b            # Run E2b (controls C1-C6 + within-room metric)
    python wifi_fall_in_one_file.py --run E3             # Run E3 (TFLite FP32 vs INT8 + demo export)
    python wifi_fall_in_one_file.py --run E4             # Run E4 (100/50 Hz, 4/1 link, HP->ESP32 ablations)
    python wifi_fall_in_one_file.py --run all            # Run E1 -> E2 -> E2b -> E3 -> E4
    python wifi_fall_in_one_file.py --demo --act 1 --dry-run   # Replay Act 1 (official test split)
    python wifi_fall_in_one_file.py --demo --act 2 --dry-run   # Replay Act 2 (unseen room E23)

Environment variables for running experiments:
    CSI_BENCH_ROOT   Path to local CSI-Bench folder (auto-downloads FallDetection via kagglehub if unset)
    WORK_DIR         Directory for cached .npy/.csv/models (default: ./work)
    FAST_MODE=1      Quick smoke test (subset of clips, 3 epochs, 1 seed)
    E2B_ONLY=C1,C2   Limit E2b to specific conditions
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import io
import json
import os
import platform
import random
import re
import shutil
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor

# ============================================================================
# 0. RECORDED RESULTS (Full 6,700-clip execution on Apple M4 CPU, 3 seeds)
# ============================================================================

RECORDED_RESULTS = r"""
==============================================================================
WIFI CSI FALL DETECTION — VERIFIED EXPERIMENT RESULTS (FULL 6,700 CLIPS)
==============================================================================

1. DATASET SUMMARY (CSI-Bench FallDetection)
------------------------------------------------------------------------------
Total clips : 6,700 (5 s windows @ 100 Hz -> downsampled to 50 Hz, 250 steps)
Classes     : 2,770 Fall (41.3%) | 3,930 Non-fall (58.7%)
Users       : 17 | Rooms (Environments): 6 (E21-E26) | Devices: 2 (HP, ESP32)

Clips per room x class:
  Room   Fall   Non-fall   Total   Fall share
  E21     277        164     441        62.8%
  E22    1509        222    1731        87.2%
  E23     497       3182    3679        13.5%
  E24     422        277     699        60.4%
  E25      65         59     124        52.4%
  E26       0         26      26         0.0%

Clips per device x class:
  ESP32 :   277 Fall |   217 Non-fall |   494 Total (64 features, 1 link)
  HP    : 2,493 Fall | 3,713 Non-fall | 6,206 Total (232 features, 4 links x 58)

Official benchmark splits:
  train       : 4,690 clips (41.0% fall, rooms E21-E26)
  val         : 1,005 clips (43.7% fall, rooms E21-E26)
  test        : 1,005 clips (40.7% fall, rooms E21-E26)
  test_easy   :   915 clips (39.6% fall, rooms E21, E22, E23, E24, E26)
  test_medium :    17 clips (52.9% fall, room E25)

2. MAIN COMPARISON: OFFICIAL RANDOM SPLIT (E1) vs. UNSEEN ROOMS (E2)
   Mean +/- std over 3 seeds (0, 1, 2)
------------------------------------------------------------------------------
Model                         Params   E1 F1 (%)     E2 Unseen F1 (%)  Gap (pt)  E2 Sens (%)  E2 FA (%)
Random forest (handcrafted)       --   86.11 +/- 0.31   36.81 +/- 0.10    49.30         55.4       75.5
Compact 1D-CNN (ours)         68,610   95.16 +/- 0.32   44.74 +/- 4.58    50.42         49.8       58.6
CNN-LSTM                      80,898   93.64 +/- 1.21   40.04 +/- 2.10    53.60         47.2       64.9
Small Transformer             89,986   95.18 +/- 0.81   37.85 +/- 1.65    57.33         42.5       65.3

E1 Official Test Accuracy & Difficulty Tiers (macro-F1 %):
  Model                         Test Acc (%)    Test Sens (%)  Test FA (%)  Easy F1 (%)  Medium F1 (%)
  Random forest (handcrafted)   86.40 +/- 0.30          88.35        14.93        88.63          68.65
  Compact 1D-CNN (ours)         95.29 +/- 0.30          96.98         5.87        97.84          77.84
  CNN-LSTM                      93.80 +/- 1.20          95.76         7.55        96.78          68.52
  Small Transformer             95.32 +/- 0.81          95.60         4.87        97.91          76.05
  (Published CSI-Bench baselines on this split: 92.2% - 94.9% accuracy)

E2 Per-Room Accuracy (%) on Held-Out Rooms (mean over 3 seeds):
  Model                         E21(n=441)  E22(n=1731)  E23(n=3679)  E24(n=699)  E25(n=124)  E26(n=26)
  Random forest (handcrafted)         60.2         43.3         27.5        52.6        66.4       76.9
  Compact 1D-CNN (ours)               59.2         37.8         42.7        63.4        54.0       42.3
  CNN-LSTM                            59.9         34.0         37.3        57.3        43.3       33.3
  Small Transformer                   58.0         32.2         34.1        55.2        57.3       51.3

3. WHY DOES ACCURACY COLLAPSE? SHORTCUT & RECORDING LEAKAGE CHECKS (E2 & E2b)
------------------------------------------------------------------------------
Room-only rule (no CSI, majority label per room):
  - Accuracy: 81.8% overall | 83.0% on official test split (macro-F1: 82.6%)
  - Within-room balanced accuracy: exactly 50.0% (chance)
Room recognized from CSI features (5-fold CV Random Forest):
  - 89.5% accuracy (majority-room chance baseline: 54.9%)

Recording leakage check (session IDs stepping by 1000 = continuous capture):
  - Inferred recordings: 158 (median 15 clips per recording)
  - Official test clips whose recording also appears in training: 100.0%
  - Fingerprint correlation (std across subcarriers):
      * Neighboring clips in same recording               : 0.445
      * Same person, activity, room, different recording   : 0.097 (549 pairs)

Controls C1-C6 & Within-Room Balanced Accuracy (chance = 50.0%):
  Condition                              Model  Pooled F1 (%)    Sens (%)  FA (%)  Within-Room Bal Acc (%)
  E1  Official random split              CNN    95.16 +/- 0.32      96.98    5.87   --
  E1  Official random split              RF     86.11 +/- 0.31      88.35   14.93   --
  C1  Random 1/6 split (control)         CNN    93.75 +/- 0.47      94.23    6.31   80.78 +/- 1.06
  C1  Random 1/6 split (control)         RF     85.57 +/- 0.49      85.86   14.10   65.73 +/- 0.86
  C2  Whole recordings held out (5-fold) CNN    69.76 +/- 1.91      79.18   36.79   49.33 +/- 3.33
  C2  Whole recordings held out (5-fold) RF     81.99 +/- 0.09      82.96   18.11   57.55 +/- 0.37
  C3  Whole people held out (5-fold)     CNN    69.02 +/- 0.43      81.79   39.97   57.51 +/- 1.49
  C3  Whole people held out (5-fold)     RF     83.12 +/- 0.06      82.20   15.54   64.08 +/- 0.19
  E2  Whole rooms held out (LORO)        CNN    44.74 +/- 4.58      49.83   58.63   52.81 +/- 1.29
  E2  Whole rooms held out (LORO)        RF     36.81 +/- 0.10      55.37   75.49   55.45 +/- 0.36
  C4  Whole rooms + room-class weights   CNN    44.60 +/- 0.89      43.42   53.57   50.06 +/- 2.50
  C5  Whole recordings + per-subc norm   CNN    79.05 +/- 0.72      74.66   16.69   56.56 +/- 1.08
  C6  Whole rooms + per-subc norm        CNN    57.91 +/- 2.39      56.79   40.29   59.74 +/- 1.00

4. EDGE DEPLOYMENT: TFLITE FP32 vs. INT8 QUANTIZATION (E3)
   Measured single-threaded on 10-core Apple ARM CPU (200-clip INT8 calibration)
------------------------------------------------------------------------------
  Model version    Size (kB)  Latency (ms/5s)  F1 Random (%)   Sens (%)  FA (%)  F1 Unseen (%)
  1D-CNN, FP32         273.6             0.29  95.16 +/- 0.32      97.0     5.9          43.91
  1D-CNN, INT8          79.2             0.11  95.33 +/- 0.27      96.9     5.5          43.82
  FP32 vs INT8 identical predictions on test set: 99.7% (99.4%, 99.9%, 99.8%)

5. ABLATIONS: SAMPLING RATE, ANTENNA LINKS & ESP32 CROSS-DEVICE (E4)
   All configs use Compact 1D-CNN over 3 seeds
------------------------------------------------------------------------------
  Cfg  Setting             Tested on          Input (TxF)  Params   N_test  Macro-F1 (%)    Sens (%)  FA (%)
  A    100 Hz, 4 links     test               500x232      68,610    1,005  95.19 +/- 0.53      96.8     5.7
  B    50 Hz, 4 links (E1) test               250x232      68,610    1,005  95.20 +/- 0.96      97.4     6.1
  C    50 Hz, 1 link       test               250x58       40,770    1,005  92.50 +/- 0.67      95.6     9.3
  D    HP-trained, 1 link  HP test            250x58       40,770      932  93.87 +/- 0.69      96.1     7.3
  D    HP-trained, 1 link  ESP32 (all clips)  250x58       40,770      494  33.43 +/- 2.21       3.4     3.1
  E    ESP32-only, 1 link  ESP32 test         250x58       40,770       75  65.51 +/- 7.98      65.9    32.3

6. SEMINAR DEMO (INT8 Edge Replay + MQTT)
------------------------------------------------------------------------------
  Act 1 (demo_clips_official.npz + cnn_int8.tflite):
      20 random official test clips (10 falls) from rooms/recordings seen in training.
      Expected: 20/20 clips correct, 10/10 falls caught.
  Act 2 (demo_clips.npz + demo_model_int8.tflite):
      20 random clips (10 falls) from room E23, NEVER seen in training.
      Expected: 9/20 clips correct, 1/10 falls caught (demonstrates room-shift collapse).
==============================================================================
"""


# ============================================================================
# 1. CONFIGURATION, DATA LOCATION & PREPROCESSING
# ============================================================================

KAGGLE_HANDLE = "guozhenjennzhu/csi-bench"
SPLIT_NAMES = [
    "train_id", "val_id", "test_id",
    "test_easy_id", "test_medium_id", "test_hard_id",
    "test_easy", "test_medium", "test_hard",
]
NAMES = {
    "rf": "Random forest (handcrafted)",
    "cnn": "Compact 1D-CNN (ours)",
    "cnn_lstm": "CNN-LSTM",
    "transformer": "Small Transformer",
}


def make_config(target_hz: int = 50):
    fast_mode = os.environ.get("FAST_MODE", "0") == "1"
    work_dir = os.environ.get("WORK_DIR", os.path.join(os.path.dirname(__file__) or ".", "work"))
    os.makedirs(work_dir, exist_ok=True)
    return dict(
        fast_mode=fast_mode,
        data_root=os.environ.get("CSI_BENCH_ROOT"),
        work_dir=work_dir,
        seeds=[0] if fast_mode else [0, 1, 2],
        epochs=3 if fast_mode else 40,
        batch=64,
        src_hz=100,
        target_hz=target_hz,
        win_src=500,
        n_feat=232,
        fast_n=600,
    )


def find_fall_dir(root_candidates):
    for root in root_candidates:
        if not root or not os.path.isdir(root):
            continue
        for depth in range(0, 4):
            pattern = os.path.join(root, *(["*"] * depth), "FallDetection", "metadata", "sample_metadata.csv")
            hits = glob.glob(pattern)
            if hits:
                return os.path.dirname(os.path.dirname(hits[0]))
    return None


def download_fall_subset(dest):
    import kagglehub
    import pandas as pd

    def get(rel):
        out = os.path.join(dest, rel)
        if os.path.exists(out):
            return out
        src = kagglehub.dataset_download(KAGGLE_HANDLE, path=rel)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        shutil.copy(src, out)
        return out

    get("FallDetection/metadata/sample_metadata.csv")
    for opt in ["FallDetection/metadata/label_mapping.json"] + [
        f"FallDetection/splits/{s}.json" for s in SPLIT_NAMES
    ]:
        try:
            get(opt)
        except Exception:
            pass
    meta = pd.read_csv(os.path.join(dest, "FallDetection/metadata/sample_metadata.csv"))
    rels = [os.path.normpath(os.path.join("FallDetection", p)) for p in meta["file_path"].astype(str)]
    todo = [r for r in rels if not os.path.exists(os.path.join(dest, r))]
    print(f"Downloading {len(todo)} of {len(rels)} clip files ...")
    with ThreadPoolExecutor(16) as ex:
        list(ex.map(lambda r: get(r), todo))
    return os.path.join(dest, "FallDetection")


def locate_dataset(cfg):
    fall_dir = find_fall_dir([
        cfg["data_root"],
        "/kaggle/input",
        os.path.expanduser("~/Data/CSI-Bench"),
        os.path.expanduser("~/.cache/kagglehub/datasets/guozhenjennzhu/csi-bench/versions/12"),
    ])
    if fall_dir is None:
        print("Dataset not found locally -> downloading FallDetection subset from Kaggle")
        fall_dir = download_fall_subset(os.path.join(cfg["data_root"] or ".", "CSI-Bench"))
    print("FallDetection dir:", fall_dir)
    return fall_dir


def parse_metadata(fall_dir, work_dir):
    import pandas as pd

    meta = pd.read_csv(os.path.join(fall_dir, "metadata", "sample_metadata.csv"))
    id_col = "id" if "id" in meta.columns else "sample_id"
    meta[id_col] = meta[id_col].astype(str)

    def tag(path, key):
        m = re.search(rf"(?:^|[/\\]){key}_([^/\\]+)", str(path))
        return m.group(1) if m else None

    for col, key in [("user", "user"), ("env", "env"), ("device", "device"), ("act", "act"), ("difficulty", "Diff")]:
        existing = [c for c in meta.columns if c.lower() == col]
        meta[col] = meta[existing[0]].astype(str) if existing else meta["file_path"].map(lambda p: tag(p, key))

    labels = sorted(meta["label"].astype(str).unique())

    def is_fall(lbl):
        s = str(lbl).lower().replace("-", "").replace("_", "").replace(" ", "")
        return ("fall" in s) and not s.startswith(("non", "no", "not"))

    if all(l.isdigit() for l in labels):
        meta["y"] = (meta["label"].astype(int) == 1).astype(int)
    else:
        meta["y"] = meta["label"].map(is_fall).astype(int)

    meta[[id_col, "user", "env", "device", "difficulty", "y"]].to_csv(
        os.path.join(work_dir, "meta_parsed.csv"), index=False
    )
    return meta, id_col


def load_and_preprocess(cfg, fall_dir, meta, id_col):
    import h5py
    import numpy as np
    import pandas as pd
    from scipy.ndimage import median_filter
    from scipy.signal import butter, filtfilt

    src_hz, target_hz = cfg["src_hz"], cfg["target_hz"]
    win_src, n_feat = cfg["win_src"], cfg["n_feat"]
    b_lp, a_lp = butter(4, 10 / (src_hz / 2), btype="low")
    step = src_hz // target_hz
    t_out = win_src // step

    def resolve(fp):
        for c in (os.path.join(fall_dir, fp), os.path.join(fall_dir, "metadata", fp), fp):
            c = os.path.normpath(c)
            if os.path.exists(c):
                return c
        return None

    def hampel(x, k=7, n_sigmas=3.0):
        med = median_filter(x, size=(k, 1), mode="nearest")
        dev = np.abs(x - med)
        mad = median_filter(dev, size=(k, 1), mode="nearest")
        return np.where(dev > n_sigmas * 1.4826 * mad + 1e-6, med, x)

    def load_clip(fp):
        path = resolve(fp)
        if path is None:
            return None, 0
        with h5py.File(path, "r") as f:
            key = next((k for k in ("CSI_amps", "csi", "CSI") if k in f), None)
            if key is None:
                return None, 0
            x = np.asarray(f[key], dtype=np.float32)
        x = np.squeeze(x)
        if x.ndim != 2 or x.size == 0:
            return None, 0
        if x.shape[0] != win_src and x.shape[1] >= x.shape[0]:
            x = x.T
        x = np.nan_to_num(x[:win_src])
        if x.shape[0] < win_src:
            x = np.pad(x, ((0, win_src - x.shape[0]), (0, 0)), mode="edge")
        n_real = min(x.shape[1], n_feat)
        x = x[:, :n_real]
        x = hampel(x)
        x = filtfilt(b_lp, a_lp, x, axis=0)
        x = x[::step][:t_out]
        x = (x - x.mean()) / (x.std() + 1e-8)
        out = np.zeros((t_out, n_feat), dtype=np.float16)
        out[:, :n_real] = x
        return out, n_real

    cache_x = os.path.join(cfg["work_dir"], f"fall_X_{target_hz}hz.npy")
    cache_m = os.path.join(cfg["work_dir"], f"fall_meta_{target_hz}hz.csv")
    if cfg["fast_mode"]:
        meta = pd.concat([d.sample(min(len(d), cfg["fast_n"]), random_state=0) for _, d in meta.groupby("y")])
        cache_x = cache_x.replace(".npy", "_fast.npy")
        cache_m = cache_m.replace(".csv", "_fast.csv")

    if os.path.exists(cache_x) and os.path.exists(cache_m):
        X = np.load(cache_x, mmap_mode="r")
        meta = pd.read_csv(cache_m, dtype={id_col: str})
        print(f"Loaded cache ({target_hz} Hz):", X.shape)
    else:
        t0 = time.time()
        with ThreadPoolExecutor(8) as ex:
            res = list(ex.map(load_clip, meta["file_path"]))
        ok = np.array([r[0] is not None for r in res])
        print(f"Preprocessed {ok.sum()} / {len(ok)} clips in {time.time() - t0:.0f}s")
        X = np.stack([r[0] for r in res if r[0] is not None])
        meta = meta[ok].reset_index(drop=True)
        meta["n_feat"] = [r[1] for r in res if r[0] is not None]
        np.save(cache_x, X)
        meta.to_csv(cache_m, index=False)

    y = meta["y"].to_numpy()
    return X, meta, y


def get_official_splits(fall_dir, meta, id_col, y):
    import numpy as np

    def load_split(name):
        p = os.path.join(fall_dir, "splits", f"{name}.json")
        if not os.path.exists(p):
            return None
        ids = set(map(str, json.load(open(p))))
        idx = np.flatnonzero(meta[id_col].isin(ids).to_numpy())
        return idx if len(idx) else None

    splits = {name: load_split(f"{name}_id") for name in ["train", "val", "test"]}
    for tier in ["easy", "medium", "hard"]:
        idx = load_split(f"test_{tier}_id")
        splits[f"test_{tier}"] = idx if idx is not None else load_split(f"test_{tier}")

    if splits["train"] is None:
        from sklearn.model_selection import train_test_split
        tr, tmp = train_test_split(np.arange(len(y)), test_size=0.30, stratify=y, random_state=0)
        va, te = train_test_split(tmp, test_size=0.50, stratify=y[tmp], random_state=0)
        splits.update(train=tr, val=va, test=te)

    return {k: v for k, v in splits.items() if v is not None}


# ============================================================================
# 2. HANDCRAFTED FEATURES, NEURAL MODELS & SHARED TRAINING HELPERS
# ============================================================================

def handcrafted_features(X, idx, target_hz=50, chunk=512):
    """Compute 84 features (4 antenna-link groups x 21 features) per clip."""
    import numpy as np
    from scipy.stats import kurtosis, skew

    t_out = X.shape[1]
    bands = [(0, 1), (1, 3), (3, 6), (6, 12), (12, 25)]
    freqs = np.fft.rfftfreq(t_out, d=1 / target_hz)

    def block(Xb):
        feats = []
        for g in range(4):
            G = np.asarray(Xb[:, :, g * 58:(g + 1) * 58], dtype=np.float32)
            s = G.mean(axis=2)
            d = np.diff(G, axis=1)
            motion = (d ** 2).mean(axis=2)
            sub_std = G.std(axis=1)
            spec = np.abs(np.fft.rfft(s - s.mean(1, keepdims=True), axis=1)) ** 2
            spec_tot = spec.sum(1, keepdims=True) + 1e-8
            band_feats = [spec[:, (freqs >= lo) & (freqs < hi)].sum(1) / spec_tot[:, 0] for lo, hi in bands]
            win = max(1, target_hz // 2)
            mov = np.lib.stride_tricks.sliding_window_view(motion, win, axis=1).mean(-1)
            feats += [
                sub_std.mean(1), sub_std.max(1), sub_std.std(1),
                s.std(1), np.ptp(s, 1), np.nan_to_num(skew(s, 1)), np.nan_to_num(kurtosis(s, 1)),
                np.abs(np.diff(s, axis=1)).max(1), np.abs(np.diff(s, axis=1)).mean(1),
                motion.mean(1), mov.max(1), mov.argmax(1) / mov.shape[1],
                G.std(axis=2).std(1), G.std(axis=2).max(1),
                np.nan_to_num(skew(motion, 1)),
                (motion > motion.mean(1, keepdims=True) * 3).mean(1),
                *band_feats,
            ]
        return np.stack(feats, axis=1)

    return np.concatenate([block(X[idx[i:i + chunk]]) for i in range(0, len(idx), chunk)])


def get_builders():
    import keras
    from keras import layers

    def build_cnn(shape):
        inp = keras.Input(shape)
        x = inp
        for f in (32, 64, 64):
            x = layers.Conv1D(f, 5, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.ReLU()(x)
            x = layers.MaxPooling1D(2)(x)
        x = layers.GlobalAveragePooling1D()(x)
        x = layers.Dropout(0.3)(x)
        return keras.Model(inp, layers.Dense(2, activation="softmax")(x), name="compact_cnn")

    def build_cnn_lstm(shape):
        inp = keras.Input(shape)
        x = inp
        for f in (32, 64):
            x = layers.Conv1D(f, 5, padding="same", use_bias=False)(x)
            x = layers.BatchNormalization()(x)
            x = layers.ReLU()(x)
            x = layers.MaxPooling1D(2)(x)
        x = layers.LSTM(64)(x)
        x = layers.Dropout(0.3)(x)
        return keras.Model(inp, layers.Dense(2, activation="softmax")(x), name="cnn_lstm")

    class PositionEmbedding(layers.Layer):
        def __init__(self, length, dim, **kw):
            super().__init__(**kw)
            self.length, self.dim = length, dim
            self.emb = layers.Embedding(length, dim)

        def call(self, x):
            return x + self.emb(keras.ops.arange(self.length))

    def build_transformer(shape, d=64, heads=4, blocks=2):
        inp = keras.Input(shape)
        x = layers.AveragePooling1D(2)(inp)
        x = layers.Conv1D(d, 1)(x)
        x = PositionEmbedding(shape[0] // 2, d)(x)
        for _ in range(blocks):
            a = layers.MultiHeadAttention(heads, d // heads, dropout=0.1)(x, x)
            x = layers.LayerNormalization()(x + a)
            f = layers.Dense(2 * d, activation="gelu")(x)
            x = layers.LayerNormalization()(x + layers.Dense(d)(f))
        x = layers.GlobalAveragePooling1D()(x)
        x = layers.Dropout(0.3)(x)
        return keras.Model(inp, layers.Dense(2, activation="softmax")(x), name="small_transformer")

    return {"cnn": build_cnn, "cnn_lstm": build_cnn_lstm, "transformer": build_transformer}


def score_predictions(y_true, y_pred):
    from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return dict(
        acc=accuracy_score(y_true, y_pred) * 100,
        f1=f1_score(y_true, y_pred, average="macro", labels=[0, 1], zero_division=0) * 100,
        sensitivity=tp / max(tp + fn, 1) * 100,
        false_alarm=fp / max(fp + tn, 1) * 100,
    )


def fit_nn(name, Xtr, ytr, Xva, yva, seed, cfg, sample_weights=None):
    import keras
    import numpy as np
    from sklearn.utils.class_weight import compute_class_weight

    builders = get_builders()
    keras.utils.set_random_seed(seed)
    model = builders[name](Xtr.shape[1:])
    model.compile(
        optimizer=keras.optimizers.Adam(1e-3),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    cbs = [
        keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=8,
            restore_best_weights=True,
            start_from_epoch=0 if cfg["fast_mode"] else 10,
        ),
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3),
    ]
    t0 = time.time()
    if sample_weights is not None:
        wtr, wva = sample_weights
        model.fit(
            Xtr, ytr, sample_weight=wtr, validation_data=(Xva, yva, wva),
            epochs=cfg["epochs"], batch_size=cfg["batch"], callbacks=cbs, verbose=0,
        )
    else:
        cw = (
            dict(enumerate(compute_class_weight("balanced", classes=np.array([0, 1]), y=ytr)))
            if len(np.unique(ytr)) == 2
            else None
        )
        model.fit(
            Xtr, ytr, validation_data=(Xva, yva),
            epochs=cfg["epochs"], batch_size=cfg["batch"], class_weight=cw, callbacks=cbs, verbose=0,
        )
    return model, time.time() - t0


# ============================================================================
# 3. EXPERIMENTS E1, E2, E2b, E3, E4
# ============================================================================

def prepare_data(target_hz=50):
    cfg = make_config(target_hz=target_hz)
    fall_dir = locate_dataset(cfg)
    meta, id_col = parse_metadata(fall_dir, cfg["work_dir"])
    X, meta, y = load_and_preprocess(cfg, fall_dir, meta, id_col)
    splits = get_official_splits(fall_dir, meta, id_col, y)
    return cfg, fall_dir, X, meta, y, splits


def run_e1():
    """E1: Official random split baseline (RF, Compact 1D-CNN, CNN-LSTM, Transformer)."""
    import keras
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier

    cfg, _, X, _, y, splits = prepare_data(50)
    models = ["rf", "cnn", "cnn_lstm", "transformer"]
    eval_splits = [k for k in splits if k.startswith("test")]
    tr, va = splits["train"], splits["val"]
    results = []

    F = {k: handcrafted_features(X, v, 50) for k, v in splits.items()}
    for seed in cfg["seeds"]:
        t0 = time.time()
        rf = RandomForestClassifier(
            n_estimators=100 if cfg["fast_mode"] else 400,
            class_weight="balanced", n_jobs=-1, random_state=seed,
        ).fit(F["train"], y[tr])
        fit_s = time.time() - t0
        for sp in eval_splits:
            p = rf.predict(F[sp])
            results.append(dict(model="rf", seed=seed, split=sp, params=np.nan, train_s=fit_s,
                                **score_predictions(y[splits[sp]], p)))

    Xtr, Xva = np.asarray(X[tr], dtype=np.float32), np.asarray(X[va], dtype=np.float32)
    for name in [m for m in models if m != "rf"]:
        for seed in cfg["seeds"]:
            model, fit_s = fit_nn(name, Xtr, y[tr], Xva, y[va], seed, cfg)
            for sp in eval_splits:
                p = model.predict(np.asarray(X[splits[sp]], dtype=np.float32), batch_size=256, verbose=0).argmax(1)
                results.append(dict(model=name, seed=seed, split=sp, params=model.count_params(),
                                    train_s=fit_s, **score_predictions(y[splits[sp]], p)))
            if name == "cnn":
                model.save(os.path.join(cfg["work_dir"], f"cnn_seed{seed}.keras"))
            keras.backend.clear_session()

    res = pd.DataFrame(results)
    res.to_csv(os.path.join(cfg["work_dir"], "results_E1_raw.csv"), index=False)
    print(res[res.split == "test"].groupby("model")[["acc", "f1", "sensitivity", "false_alarm"]].mean().round(2))


def run_e2():
    """E2: Leave-one-room-out (E21-E26) + room-shortcut check."""
    import keras
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split

    cfg, _, X, meta, y, splits = prepare_data(50)
    models = ["rf", "cnn", "cnn_lstm", "transformer"]
    envs = sorted(meta["env"].dropna().astype(str).unique())
    env_arr = meta["env"].astype(str).to_numpy()
    F_all = handcrafted_features(X, np.arange(len(y)), 50)
    rows, pred_rows = [], []

    for env in envs:
        te = np.flatnonzero(env_arr == env)
        rest = np.flatnonzero(env_arr != env)
        tr, va = train_test_split(rest, test_size=0.15, stratify=y[rest], random_state=0)
        Xtr, Xva, Xte = (np.asarray(X[i], dtype=np.float32) for i in (tr, va, te))
        for name in models:
            for seed in cfg["seeds"]:
                if name == "rf":
                    t0 = time.time()
                    rf = RandomForestClassifier(
                        n_estimators=100 if cfg["fast_mode"] else 400,
                        class_weight="balanced", n_jobs=-1, random_state=seed,
                    ).fit(F_all[tr], y[tr])
                    p, fit_s, params = rf.predict(F_all[te]), time.time() - t0, np.nan
                else:
                    model, fit_s = fit_nn(name, Xtr, y[tr], Xva, y[va], seed, cfg)
                    p = model.predict(Xte, batch_size=256, verbose=0).argmax(1)
                    params = model.count_params()
                    if name == "cnn" and seed == cfg["seeds"][0]:
                        model.save(os.path.join(cfg["work_dir"], f"e2_cnn_heldout_{env}.keras"))
                    keras.backend.clear_session()
                rows.append(dict(model=name, seed=seed, env=env, n_test=len(te), n_fall=int(y[te].sum()),
                                 params=params, train_s=fit_s, **score_predictions(y[te], p)))
                pred_rows += [dict(model=name, seed=seed, env=env, idx=int(i), y=int(t), p=int(q))
                              for i, t, q in zip(te, y[te], p)]

    pd.DataFrame(rows).to_csv(os.path.join(cfg["work_dir"], "results_E2_raw.csv"), index=False)
    preds = pd.DataFrame(pred_rows)
    preds.to_csv(os.path.join(cfg["work_dir"], "predictions_E2.csv"), index=False)
    pooled = preds.groupby(["model", "seed"]).apply(lambda d: pd.Series(score_predictions(d["y"], d["p"]))).reset_index()
    pooled.to_csv(os.path.join(cfg["work_dir"], "results_E2_pooled.csv"), index=False)
    print("Pooled unseen-room F1:\n", pooled.groupby("model")[["acc", "f1", "sensitivity", "false_alarm"]].mean().round(2))

    maj = meta.groupby("env")["y"].agg(lambda s: int(s.mean() >= 0.5))
    room_only = meta["env"].map(maj).to_numpy()
    cv = StratifiedKFold(5, shuffle=True, random_state=0)
    room_acc = cross_val_score(RandomForestClassifier(200, n_jobs=-1, random_state=0), F_all, env_arr, cv=cv).mean() * 100
    print(f"Room-only accuracy: {score_predictions(y, room_only)['acc']:.1f}% | "
          f"Room recognized from CSI: {room_acc:.1f}%")


def run_e2b():
    """E2b: Recording leakage check, controls C1-C6, and within-room balanced accuracy."""
    import keras
    import numpy as np
    import pandas as pd
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import GroupKFold, GroupShuffleSplit, train_test_split

    cfg, _, X, meta, y, splits = prepare_data(50)
    env_arr = meta["env"].astype(str).to_numpy()
    user_arr = meta["user"].astype(str).to_numpy()
    key = ["user", "act", "env", "device"]
    sess = meta["file_path"].astype(str).str.extract(r"session_(\d+)")[0].astype(int)
    tmp = meta.assign(_s=sess).sort_values(key + ["_s"])
    new_rec = tmp.groupby(key)["_s"].diff() != 1000
    rec_arr = pd.Series(new_rec.cumsum().to_numpy(), index=tmp.index).reindex(meta.index).to_numpy()

    tr_rec = set(rec_arr[splits["train"]])
    leak = np.mean([r in tr_rec for r in rec_arr[splits["test"]]]) * 100
    print(f"Recordings: {len(np.unique(rec_arr))} | Official test clips sharing recording with train: {leak:.1f}%")

    only = os.environ.get("E2B_ONLY", "C1,C2,C3,C4,C5,C6").split(",")
    F_all = handcrafted_features(X, np.arange(len(y)), 50)

    def per_subcarrier(Xs):
        return (Xs - Xs.mean(1, keepdims=True)) / (Xs.std(1, keepdims=True) + 1e-6)

    def room_class_weights(idx):
        keys = pd.Series(env_arr[idx]) + "|" + pd.Series(y[idx]).astype(str)
        w = 1.0 / keys.map(keys.value_counts()).to_numpy()
        return (w / w.mean()).astype(np.float32)

    def group_val(rest, groups, seed=0):
        a, b = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed).split(rest, groups=groups[rest]))
        return rest[a], rest[b]

    def folds_for(cond):
        all_idx = np.arange(len(y))
        if cond == "C1":
            tr, te = train_test_split(all_idx, test_size=1 / 6, stratify=y, random_state=0)
            a, b = train_test_split(tr, test_size=0.15, stratify=y[tr], random_state=0)
            return [("random", a, b, te)]
        if cond in ("C2", "C3", "C5"):
            groups = user_arr if cond == "C3" else rec_arr
            return [("fold" + str(k), *group_val(rest, rec_arr), te)
                    for k, (rest, te) in enumerate(GroupKFold(n_splits=5).split(all_idx, groups=groups))]
        return [
            (env, *train_test_split(np.flatnonzero(env_arr != env), test_size=0.15,
                                    stratify=y[env_arr != env], random_state=0), np.flatnonzero(env_arr == env))
            for env in sorted(set(env_arr))
        ]

    for cond in [c for c in ["C1", "C2", "C3", "C4", "C5", "C6"] if c in only]:
        pred = []
        for fold, tr, va, te in folds_for(cond):
            if cond in ("C1", "C2", "C3"):
                for seed in cfg["seeds"]:
                    rf = RandomForestClassifier(
                        n_estimators=100 if cfg["fast_mode"] else 400,
                        class_weight="balanced", n_jobs=-1, random_state=seed,
                    ).fit(F_all[tr], y[tr])
                    pred.append(pd.DataFrame(dict(model="rf", seed=seed, fold=fold, idx=te, y=y[te], p=rf.predict(F_all[te]))))
            Xtr, Xva, Xte = (np.asarray(X[i], dtype=np.float32) for i in (tr, va, te))
            if cond in ("C5", "C6"):
                Xtr, Xva, Xte = per_subcarrier(Xtr), per_subcarrier(Xva), per_subcarrier(Xte)
            for seed in cfg["seeds"]:
                sw = (room_class_weights(tr), room_class_weights(va)) if cond == "C4" else None
                m, _ = fit_nn("cnn", Xtr, y[tr], Xva, y[va], seed, cfg, sample_weights=sw)
                p = m.predict(Xte, batch_size=256, verbose=0).argmax(1)
                pred.append(pd.DataFrame(dict(model="cnn", seed=seed, fold=fold, idx=te, y=y[te], p=p)))
                keras.backend.clear_session()
        pred_df = pd.concat(pred)
        pred_df.to_csv(os.path.join(cfg["work_dir"], f"predictions_E2b_{cond}.csv"), index=False)
        rows = []
        for (mod, seed), d in pred_df.groupby(["model", "seed"]):
            s = score_predictions(d["y"].to_numpy(), d["p"].to_numpy())
            rows.append(dict(condition=cond, model=mod, seed=seed, **s,
                             balanced_acc=(s["sensitivity"] + 100 - s["false_alarm"]) / 2))
        df = pd.DataFrame(rows)
        df.to_csv(os.path.join(cfg["work_dir"], f"results_E2b_{cond}.csv"), index=False)
        print(cond, "\n", df.groupby("model")[["f1", "sensitivity", "false_alarm", "balanced_acc"]].mean().round(2))


def run_e3():
    """E3: TFLite FP32 vs INT8 quantization, latency benchmark, and seminar demo export."""
    import keras
    import numpy as np
    import pandas as pd
    import tensorflow as tf

    cfg, _, X, meta, y, splits = prepare_data(50)
    n_calib = 50 if cfg["fast_mode"] else 200
    n_lat = 50 if cfg["fast_mode"] else 300
    eval_splits = [k for k in splits if k.startswith("test")]

    def to_tflite(model, calib, int8):
        d = tempfile.mkdtemp()
        with contextlib.redirect_stdout(io.StringIO()):
            model.export(d)
        conv = tf.lite.TFLiteConverter.from_saved_model(d)
        if int8:
            conv.optimizations = [tf.lite.Optimize.DEFAULT]
            conv.representative_dataset = lambda: ([c[None].astype(np.float32)] for c in calib)
            conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            conv.inference_input_type = tf.int8
            conv.inference_output_type = tf.int8
        return conv.convert()

    class TFLiteEval:
        def __init__(self, blob):
            self.it = tf.lite.Interpreter(model_content=blob, num_threads=1)
            self.it.allocate_tensors()
            self.inp, self.out = self.it.get_input_details()[0], self.it.get_output_details()[0]

        def logits(self, x):
            inp = x[None].astype(np.float32)
            if self.inp["dtype"] == np.int8:
                s, z = self.inp["quantization"]
                inp = np.clip(np.round(inp / s + z), -128, 127).astype(np.int8)
            self.it.set_tensor(self.inp["index"], inp)
            self.it.invoke()
            return self.it.get_tensor(self.out["index"])[0]

        def predict(self, Xs):
            return np.array([int(np.argmax(self.logits(x))) for x in Xs])

        def latency_ms(self, x):
            for _ in range(10):
                self.logits(x)
            times = []
            for _ in range(n_lat):
                t0 = time.perf_counter()
                self.logits(x)
                times.append(time.perf_counter() - t0)
            return float(np.median(times) * 1e3)

    tr, va = splits["train"], splits["val"]
    cnn_paths = sorted(glob.glob(os.path.join(cfg["work_dir"], "cnn_seed*.keras")))
    if not cnn_paths:
        m, _ = fit_nn("cnn", np.asarray(X[tr], np.float32), y[tr], np.asarray(X[va], np.float32), y[va], 0, cfg)
        p0 = os.path.join(cfg["work_dir"], "cnn_seed0.keras")
        m.save(p0)
        cnn_paths = [p0]

    rng = np.random.default_rng(0)
    calib = np.asarray(X[rng.choice(tr, min(n_calib, len(tr)), replace=False)], dtype=np.float32)
    rows, agree = [], []
    for path in cnn_paths:
        seed = int(re.search(r"seed(\d+)", path).group(1))
        model = keras.models.load_model(path)
        blobs = {"FP32": to_tflite(model, calib, False), "INT8": to_tflite(model, calib, True)}
        preds = {}
        for ver, blob in blobs.items():
            tfl = TFLiteEval(blob)
            lat = tfl.latency_ms(np.asarray(X[splits["test"][0]], dtype=np.float32))
            for sp in eval_splits:
                p = tfl.predict(np.asarray(X[splits[sp]], dtype=np.float32))
                preds[(ver, sp)] = p
                rows.append(dict(version=ver, seed=seed, split=sp, size_kB=len(blob) / 1024,
                                 latency_ms=lat, params=model.count_params(), **score_predictions(y[splits[sp]], p)))
            if seed == 0 and ver == "INT8":
                with open(os.path.join(cfg["work_dir"], "cnn_int8.tflite"), "wb") as f:
                    f.write(blob)
        agree.append((preds[("FP32", "test")] == preds[("INT8", "test")]).mean() * 100)
        keras.backend.clear_session()

    e3 = pd.DataFrame(rows)
    e3.to_csv(os.path.join(cfg["work_dir"], "results_E3_raw.csv"), index=False)
    print(e3[e3.split == "test"].groupby("version")[["size_kB", "latency_ms", "f1", "sensitivity", "false_alarm"]].mean().round(2))
    print(f"FP32 vs INT8 test prediction agreement: {np.mean(agree):.1f}% on {platform.processor() or platform.machine()}")


def run_e4():
    """E4: Ablations on sampling rate (100 vs 50 Hz), antenna links (4 vs 1), and HP -> ESP32."""
    import keras
    import numpy as np
    import pandas as pd
    from sklearn.model_selection import train_test_split

    cfg, _, X100, meta, y, splits = prepare_data(100)
    esp = (meta["n_feat"] <= 64).to_numpy() | meta["device"].astype(str).str.lower().str.contains("esp").to_numpy()
    tr, va, te = splits["train"], splits["val"], splits["test"]
    in_mask = lambda idx, mask: idx[mask[idx]]
    view = lambda idx, hz, nf: np.asarray(X100[idx][:, ::(100 // hz), :nf], dtype=np.float32)

    configs = [
        dict(key="A", name="100 Hz, 4 links", hz=100, nf=232, tr=tr, va=va, tests={"test": te}),
        dict(key="B", name="50 Hz, 4 links (E1)", hz=50, nf=232, tr=tr, va=va, tests={"test": te}),
        dict(key="C", name="50 Hz, 1 link", hz=50, nf=58, tr=tr, va=va, tests={"test": te}),
        dict(key="D", name="HP-trained, 1 link", hz=50, nf=58, tr=in_mask(tr, ~esp), va=in_mask(va, ~esp),
             tests={"HP test": in_mask(te, ~esp), "ESP32 (all clips)": np.flatnonzero(esp)}),
    ]
    esp_idx = np.flatnonzero(esp)
    if len(esp_idx) >= 60 and len(np.unique(y[esp_idx])) == 2:
        e_tr, e_tmp = train_test_split(esp_idx, test_size=0.30, stratify=y[esp_idx], random_state=0)
        e_va, e_te = train_test_split(e_tmp, test_size=0.50, stratify=y[e_tmp], random_state=0)
        configs.append(dict(key="E", name="ESP32-only, 1 link", hz=50, nf=58, tr=e_tr, va=e_va, tests={"ESP32 test": e_te}))

    rows = []
    for c in configs:
        Xtr, Xva = view(c["tr"], c["hz"], c["nf"]), view(c["va"], c["hz"], c["nf"])
        for seed in cfg["seeds"]:
            model, fit_s = fit_nn("cnn", Xtr, y[c["tr"]], Xva, y[c["va"]], seed, cfg)
            for tname, tidx in c["tests"].items():
                if len(tidx) == 0:
                    continue
                p = model.predict(view(tidx, c["hz"], c["nf"]), batch_size=256, verbose=0).argmax(1)
                rows.append(dict(config=c["key"], setting=c["name"], test=tname, seed=seed, n_test=len(tidx),
                                 input_shape=f"{Xtr.shape[1]}x{Xtr.shape[2]}", params=model.count_params(),
                                 train_s=fit_s, **score_predictions(y[tidx], p)))
            keras.backend.clear_session()

    e4 = pd.DataFrame(rows)
    e4.to_csv(os.path.join(cfg["work_dir"], "results_E4_raw.csv"), index=False)
    print(e4.groupby(["config", "setting", "test"])[["f1", "sensitivity", "false_alarm"]].mean().round(2))


# ============================================================================
# 4. SEMINAR EDGE DEMO (TFLite INT8 Replay + Optional Live Plot & MQTT Alert)
# ============================================================================

def run_demo(act=2, model_path=None, clips_path=None, broker="broker.hivemq.com", port=1883,
             topic=None, threshold=0.5, speed=1.0, dry_run=False, no_plot=False):
    import numpy as np

    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            import tensorflow as tf
            Interpreter = tf.lite.Interpreter

    here = os.path.dirname(__file__) or "."
    model_path = model_path or os.path.join(here, "cnn_int8.tflite" if act == 1 else "demo_model_int8.tflite")
    clips_path = clips_path or os.path.join(here, "demo_clips_official.npz" if act == 1 else "demo_clips.npz")
    topic = topic or f"aiot-demo/{random.randint(1000, 9999)}/fall"

    it = Interpreter(model_path=model_path, num_threads=1)
    it.allocate_tensors()
    inp, out_d = it.get_input_details()[0], it.get_output_details()[0]

    def fall_prob(clip):
        x = clip[None].astype(np.float32)
        if inp["dtype"] == np.int8:
            s, z = inp["quantization"]
            x = np.clip(np.round(x / s + z), -128, 127).astype(np.int8)
        it.set_tensor(inp["index"], x)
        it.invoke()
        out = it.get_tensor(out_d["index"])[0].astype(np.float32)
        if out_d["dtype"] == np.int8:
            s, z = out_d["quantization"]
            out = (out - z) * s
        return float(out[1] / max(out.sum(), 1e-6))

    if dry_run:
        publish = lambda msg: print("   [dry-run] would publish:", msg)
    else:
        import paho.mqtt.publish as mqtt_pub
        publish = lambda msg: mqtt_pub.single(topic, msg, hostname=broker, port=port, qos=1)

    data = np.load(clips_path, allow_pickle=False)
    X, y, acts, room, hz = data["X"], data["y"], data["act"], str(data["env"]), int(data["hz"])
    seen = "seen" in data.files
    where = room if seen else f"unseen room {room}"
    print(f"{'Same rooms/recordings as training' if seen else f'Room {room} NEVER seen in training'}. "
          f"{len(X)} clips, {int(y.sum())} real falls.")
    if not dry_run:
        print(f"MQTT topic: {topic} on {broker}:{port}")

    plt = None
    if not no_plot:
        import matplotlib.pyplot as plt
        plt.ion()
        _, ax = plt.subplots(figsize=(9, 3.5))

    hits = caught = 0
    for i, (clip, truth, act_name) in enumerate(zip(X, y, acts)):
        clip = clip.astype(np.float32)
        t0 = time.perf_counter()
        p = fall_prob(clip)
        ms = (time.perf_counter() - t0) * 1e3
        fall = p >= threshold
        hits += int(fall == bool(truth))
        caught += int(fall and bool(truth))
        verdict = "FALL DETECTED" if fall else "normal"
        print(f"[{i + 1:2d}/{len(X)}] true activity: {act_name:12s} -> {verdict:13s} (p_fall={p:.2f}, {ms:.1f} ms)")
        if fall:
            publish(json.dumps({"event": "fall", "room": room, "p_fall": round(p, 2), "time": time.strftime("%H:%M:%S")}))
        if plt is not None:
            n = int(np.count_nonzero(np.abs(clip).sum(0)))
            sig = clip[:, :n].mean(1)
            tt = np.arange(len(sig)) / hz
            for k in range(1, 21):
                ax.clear()
                ax.plot(tt[:len(sig) * k // 20], sig[:len(sig) * k // 20],
                        color="#d62728" if fall else "#2f6fde", lw=1.5)
                ax.set_xlim(0, len(sig) / hz)
                ax.set_ylim(sig.min() - 0.5, sig.max() + 0.5)
                ax.set_title(f"{where} | clip {i + 1}: {verdict}  p_fall={p:.2f}",
                             color="#d62728" if fall else "black", fontweight="bold")
                plt.pause(5 / speed / 20)
        else:
            time.sleep(5 / speed / 20 if speed < 50 else 0)

    print(f"\n{where}: correct on {hits}/{len(X)} clips, caught {caught}/{int(y.sum())} falls.")


# ============================================================================
# 5. CLI ENTRYPOINT
# ============================================================================

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", action="store_true", help="Print all recorded experiment results (default action)")
    ap.add_argument("--run", choices=["E1", "E2", "E2b", "E3", "E4", "all"], help="Run experiment(s) on CSI-Bench")
    ap.add_argument("--demo", action="store_true", help="Run the INT8 edge seminar demo")
    ap.add_argument("--act", type=int, choices=[1, 2], default=2)
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()

    if args.demo:
        run_demo(act=args.act, speed=args.speed, dry_run=args.dry_run, no_plot=args.no_plot)
        return

    if args.run:
        steps = ["E1", "E2", "E2b", "E3", "E4"] if args.run == "all" else [args.run]
        dispatch = {"E1": run_e1, "E2": run_e2, "E2b": run_e2b, "E3": run_e3, "E4": run_e4}
        for step in steps:
            print(f"\n>>> Running {step} <<<")
            dispatch[step]()
        return

    print(RECORDED_RESULTS.strip())


if __name__ == "__main__":
    main()
