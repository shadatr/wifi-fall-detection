"""Builds wifi_fall_E1.ipynb (run with the scratchpad venv python)."""
import sys
import nbformat as nbf

OUT = sys.argv[1]
cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# WiFi CSI Fall Detection — Experiment E1 (in-domain baseline)

**Project:** *Device-Free Fall Detection from WiFi Channel State Information: A Lightweight Edge-AI Model and Its Cross-Environment Robustness*

This notebook:
1. Loads the **CSI-Bench FallDetection** subset (Zhu et al., NeurIPS 2025).
2. Checks the metadata: **which rooms (environments), users and devices each clip comes from.** Experiment E2 (unseen rooms) needs this.
3. Preprocesses every 5 s clip with a Hampel outlier filter, a 10 Hz low-pass filter, downsampling 100 → 50 Hz and per-clip z-score normalization.
4. Trains and evaluates on the **official random split** (E1):
   - Random forest on handcrafted features (classic baseline)
   - **Compact 1D-CNN (our edge model, < 100k parameters)**
   - CNN-LSTM and a small Transformer (stronger baselines)
5. Reports accuracy, macro-F1, sensitivity (falls caught) and false-alarm rate, as mean ± std over 3 seeds. It saves `results_E1.csv`, the figures and the trained CNN for E3.

### How to run (recommended: Kaggle Notebooks, free GPU, no download)
1. On kaggle.com, click **Create → New Notebook → File → Import Notebook** and upload this `.ipynb`.
2. In the right panel, click **Add Input**, search **"CSI-Bench"** (by *guozhenjennzhu*) and add it. The full dataset is 81 GB, but it is mounted, not downloaded.
3. Under **Settings → Accelerator**, choose **GPU T4 x2** (or P100), then **Run All**.

### Alternative: Google Colab
Colab cannot hold the full 81 GB, so the notebook downloads **only the FallDetection files**, one file at a time. This needs your own Kaggle API token. Get it from kaggle.com → Settings → API → *Create New Token*, then add `KAGGLE_USERNAME` and `KAGGLE_KEY` as Colab **Secrets** (the key icon in the left bar). The first download takes a while, and the files are cached after that.

> Set `FAST_MODE = True` in the next cell for a 2-minute smoke test before the full run.
""")

code(r"""
# ---------------- Configuration ----------------
import os
FAST_MODE  = os.environ.get("FAST_MODE", "0") == "1"   # True = small subset + few epochs (smoke test)
DATA_ROOT  = os.environ.get("CSI_BENCH_ROOT")           # None = auto-detect (Kaggle input / Colab download)
WORK_DIR   = os.environ.get("WORK_DIR", "./work")       # cache + results go here

SEEDS      = [0] if FAST_MODE else [0, 1, 2]
EPOCHS     = 3 if FAST_MODE else 40
BATCH      = 64
SRC_HZ     = 100          # CSI-Bench sampling rate (HP device)
TARGET_HZ  = 50           # we downsample for the edge models
WIN_SRC    = 500          # 5 s at 100 Hz (benchmark standard)
N_FEAT     = 232          # 4 links x 58 subcarriers (benchmark standard; ESP32 clips are zero-padded)
MODELS     = ["rf", "cnn", "cnn_lstm", "transformer"]
FAST_N     = 600          # clips per split-size budget in FAST_MODE

os.makedirs(WORK_DIR, exist_ok=True)
print("FAST_MODE:", FAST_MODE, "| seeds:", SEEDS, "| epochs:", EPOCHS)
""")

code(r"""
import glob, json, re, time, shutil
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import h5py
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter
from scipy.signal import butter, filtfilt
from scipy.stats import skew, kurtosis
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, ConfusionMatrixDisplay
from sklearn.utils.class_weight import compute_class_weight

import tensorflow as tf
tf.get_logger().setLevel("ERROR")   # hide retracing warnings
import keras
from keras import layers

try:
    from tqdm.auto import tqdm
except ImportError:
    tqdm = lambda x, **k: x

print("TensorFlow", tf.__version__, "| Keras", keras.__version__, "| GPUs:", tf.config.list_physical_devices("GPU"))
""")

md(r"""
## 1. Locate (or download) the FallDetection data
""")

code(r"""
KAGGLE_HANDLE = "guozhenjennzhu/csi-bench"
SPLIT_NAMES = ["train_id", "val_id", "test_id",
               "test_easy_id", "test_medium_id", "test_hard_id",
               "test_easy", "test_medium", "test_hard"]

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
    # Colab path: fetch only FallDetection files from Kaggle, one by one (cached).
    try:
        from google.colab import userdata
        os.environ.setdefault("KAGGLE_USERNAME", userdata.get("KAGGLE_USERNAME"))
        os.environ.setdefault("KAGGLE_KEY", userdata.get("KAGGLE_KEY"))
    except Exception:
        pass
    try:
        import kagglehub
    except ImportError:
        os.system("pip -q install kagglehub")
        import kagglehub

    def get(rel):
        out = os.path.join(dest, rel)
        if os.path.exists(out):
            return out
        src = kagglehub.dataset_download(KAGGLE_HANDLE, path=rel)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        shutil.copy(src, out)
        return out

    get("FallDetection/metadata/sample_metadata.csv")
    for opt in ["FallDetection/metadata/label_mapping.json"] + [f"FallDetection/splits/{s}.json" for s in SPLIT_NAMES]:
        try:
            get(opt)
        except Exception:
            pass
    meta = pd.read_csv(os.path.join(dest, "FallDetection/metadata/sample_metadata.csv"))
    rels = [os.path.normpath(os.path.join("FallDetection", p)) for p in meta["file_path"].astype(str)]
    todo = [r for r in rels if not os.path.exists(os.path.join(dest, r))]
    print(f"Downloading {len(todo)} of {len(rels)} clip files ...")
    def safe_get(r):
        try:
            get(r); return None
        except Exception as e:
            return f"{r}: {e}"
    with ThreadPoolExecutor(16) as ex:
        errors = [e for e in tqdm(ex.map(safe_get, todo), total=len(todo)) if e]
    print("download errors:", len(errors), errors[:3])
    return os.path.join(dest, "FallDetection")

FALL_DIR = find_fall_dir([DATA_ROOT, "/kaggle/input", os.path.expanduser("~/Data/CSI-Bench")])
if FALL_DIR is None:
    print("Dataset not found locally -> downloading the FallDetection subset from Kaggle")
    FALL_DIR = download_fall_subset(os.path.join(DATA_ROOT or "/content", "CSI-Bench"))
print("FallDetection dir:", FALL_DIR)
print("splits available:", sorted(os.listdir(os.path.join(FALL_DIR, "splits"))))
""")

md(r"""
## 2. Metadata: rooms, users, devices, labels

The benchmark stores each clip at a path like
`sub_Human/user_U06/env_E21/act_.../device_.../Diff_.../session_....h5`.
If the CSV doesn't already include environment, user, device and difficulty columns, we parse them from that path.
""")

code(r"""
meta = pd.read_csv(os.path.join(FALL_DIR, "metadata", "sample_metadata.csv"))
ID_COL = "id" if "id" in meta.columns else "sample_id"
meta[ID_COL] = meta[ID_COL].astype(str)
print("metadata columns:", list(meta.columns))

def tag(path, key):
    m = re.search(rf"(?:^|[/\\]){key}_([^/\\]+)", str(path))
    return m.group(1) if m else None

for col, key in [("user", "user"), ("env", "env"), ("device", "device"), ("act", "act"), ("difficulty", "Diff")]:
    existing = [c for c in meta.columns if c.lower() == col]
    if existing:
        meta[col] = meta[existing[0]].astype(str)
    else:
        meta[col] = meta["file_path"].map(lambda p: tag(p, key))

# ---- binary label: 1 = fall, 0 = non-fall ----
labels = sorted(meta["label"].astype(str).unique())
print("raw labels:", labels)
def is_fall(lbl):
    s = str(lbl).lower().replace("-", "").replace("_", "").replace(" ", "")
    return ("fall" in s) and not s.startswith(("non", "no", "not"))
if all(l.isdigit() for l in labels):
    print("WARNING: numeric labels - assuming 1 = fall. Check label_mapping.json!")
    meta["y"] = (meta["label"].astype(int) == 1).astype(int)
else:
    meta["y"] = meta["label"].map(is_fall).astype(int)
print(meta.groupby("label")["y"].first().to_string())

print("\nclips per environment x class (THIS decides whether E2 is possible):")
display(pd.crosstab(meta["env"], meta["y"].map({0: "non-fall", 1: "fall"}), margins=True))
print("clips per device x class:")
display(pd.crosstab(meta["device"], meta["y"].map({0: "non-fall", 1: "fall"}), margins=True))
print("users:", meta["user"].nunique(), "| environments:", meta["env"].nunique(), "| devices:", meta["device"].nunique())
meta[[ID_COL, "user", "env", "device", "difficulty", "y"]].to_csv(os.path.join(WORK_DIR, "meta_parsed.csv"), index=False)
""")

md(r"""
## 3. Load and preprocess every clip (cached after the first run)

For each clip of shape (time, features):
- **Hampel filter** (window 7, 3σ) replaces impulsive outliers with the local median.
- **Butterworth low-pass** (4th order, 10 Hz) removes high-frequency noise. Human falls sit mostly below 10 Hz.
- **Downsample** 100 → 50 Hz, giving 250 time steps per 5 s window.
- **z-score** each clip over its real features, then zero-pad to 232 features (ESP32 clips have only 64).
""")

code(r"""
B_LP, A_LP = butter(4, 10 / (SRC_HZ / 2), btype="low")
STEP = SRC_HZ // TARGET_HZ
T_OUT = WIN_SRC // STEP

def resolve(fp):
    for c in (os.path.join(FALL_DIR, fp), os.path.join(FALL_DIR, "metadata", fp), fp):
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
    if x.shape[0] != WIN_SRC and x.shape[1] >= x.shape[0]:
        x = x.T                      # CSI-Bench files store (features, time, 1) -> make it (time, features)
    x = np.nan_to_num(x[:WIN_SRC])
    if x.shape[0] < WIN_SRC:
        x = np.pad(x, ((0, WIN_SRC - x.shape[0]), (0, 0)), mode="edge")
    n_real = min(x.shape[1], N_FEAT)
    x = x[:, :n_real]
    x = hampel(x)
    x = filtfilt(B_LP, A_LP, x, axis=0)
    x = x[::STEP][:T_OUT]
    x = (x - x.mean()) / (x.std() + 1e-8)
    out = np.zeros((T_OUT, N_FEAT), dtype=np.float16)
    out[:, :n_real] = x
    return out, n_real

cache_x = os.path.join(WORK_DIR, f"fall_X_{TARGET_HZ}hz.npy")
cache_m = os.path.join(WORK_DIR, f"fall_meta_{TARGET_HZ}hz.csv")
if FAST_MODE:
    meta = pd.concat([d.sample(min(len(d), FAST_N), random_state=0) for _, d in meta.groupby("y")])
    cache_x, cache_m = cache_x.replace(".npy", "_fast.npy"), cache_m.replace(".csv", "_fast.csv")

if os.path.exists(cache_x) and os.path.exists(cache_m):
    X = np.load(cache_x, mmap_mode="r")
    meta = pd.read_csv(cache_m, dtype={ID_COL: str})
    print("loaded cache:", X.shape)
else:
    t0 = time.time()
    with ThreadPoolExecutor(8) as ex:
        res = list(tqdm(ex.map(load_clip, meta["file_path"]), total=len(meta)))
    ok = np.array([r[0] is not None for r in res])
    print(f"loaded {ok.sum()} / {len(ok)} clips in {time.time()-t0:.0f}s ({(~ok).sum()} missing/unreadable)")
    X = np.stack([r[0] for r in res if r[0] is not None])
    meta = meta[ok].reset_index(drop=True)
    meta["n_feat"] = [r[1] for r in res if r[0] is not None]
    np.save(cache_x, X)
    meta.to_csv(cache_m, index=False)
y = meta["y"].to_numpy()
print("X:", X.shape, X.dtype, f"({X.nbytes/1e9:.2f} GB) | falls: {y.mean():.1%}")
print("feature width per device:\n", meta.groupby("device")["n_feat"].agg(["min", "max", "count"]))
""")

code(r"""
# Visual sanity check for the paper's Figure 2: a fall vs. a non-fall clip
fig, axes = plt.subplots(1, 2, figsize=(11, 3.2), sharey=True)
for ax, cls, name in zip(axes, [1, 0], ["Fall", "Non-fall"]):
    i = int(np.flatnonzero(y == cls)[0])
    n = int(meta.loc[i, "n_feat"])
    im = ax.imshow(np.asarray(X[i, :, :n], dtype=np.float32).T, aspect="auto", origin="lower",
                   extent=[0, WIN_SRC / SRC_HZ, 0, n], cmap="viridis", vmin=-2.5, vmax=2.5)
    ax.set_title(f"{name}  (env {meta.loc[i,'env']}, {meta.loc[i,'act']})")
    ax.set_xlabel("time (s)")
axes[0].set_ylabel("link x subcarrier index")
fig.colorbar(im, ax=axes, label="normalized amplitude")
plt.savefig(os.path.join(WORK_DIR, "fig_csi_examples.png"), dpi=200, bbox_inches="tight")
plt.show()
""")

md(r"""
## 4. Official split (E1: random split, rooms shared between train and test)
""")

code(r"""
def load_split(name):
    p = os.path.join(FALL_DIR, "splits", f"{name}.json")
    if not os.path.exists(p):
        return None
    ids = set(map(str, json.load(open(p))))
    idx = np.flatnonzero(meta[ID_COL].isin(ids).to_numpy())
    return idx if len(idx) else None

splits = {}
for name in ["train", "val", "test"]:
    splits[name] = load_split(f"{name}_id")
for tier in ["easy", "medium", "hard"]:
    idx = load_split(f"test_{tier}_id")
    splits[f"test_{tier}"] = idx if idx is not None else load_split(f"test_{tier}")

if splits["train"] is None:   # fallback: stratified 70/15/15 if split files are missing
    print("WARNING: official split files not found -> stratified 70/15/15 split")
    from sklearn.model_selection import train_test_split
    tr, tmp = train_test_split(np.arange(len(y)), test_size=0.30, stratify=y, random_state=0)
    va, te = train_test_split(tmp, test_size=0.50, stratify=y[tmp], random_state=0)
    splits.update(train=tr, val=va, test=te)

splits = {k: v for k, v in splits.items() if v is not None}
for k, v in splits.items():
    print(f"{k:12s} n={len(v):5d}  falls={y[v].mean():.1%}  envs={sorted(meta.loc[v,'env'].unique())}")
EVAL_SPLITS = [k for k in splits if k.startswith("test")]
""")

md(r"""
## 5. Models

**Random forest:** 21 handcrafted features for each of the 4 antenna-link groups: temporal variability, motion energy, distribution shape and spectral band energy.

**Compact 1D-CNN (ours):** three Conv1D(k=5) + BatchNorm + ReLU + MaxPool blocks (32 → 64 → 64 filters), then global average pooling, dropout 0.3 and a 2-way softmax.
""")

code(r"""
BANDS = [(0, 1), (1, 3), (3, 6), (6, 12), (12, 25)]   # Hz
FREQS = np.fft.rfftfreq(T_OUT, d=1 / TARGET_HZ)

def handcrafted(Xb):
    # Xb: (n, T, 232) -> (n, 4*21) features, computed per link group of 58 subcarriers
    feats = []
    for g in range(4):
        G = np.asarray(Xb[:, :, g * 58:(g + 1) * 58], dtype=np.float32)
        s = G.mean(axis=2)                                   # mean amplitude over subcarriers (n, T)
        d = np.diff(G, axis=1)
        motion = (d ** 2).mean(axis=2)                       # motion energy per step (n, T-1)
        sub_std = G.std(axis=1)                              # temporal std per subcarrier (n, 58)
        spec = np.abs(np.fft.rfft(s - s.mean(1, keepdims=True), axis=1)) ** 2
        spec_tot = spec.sum(1, keepdims=True) + 1e-8
        bands = [spec[:, (FREQS >= lo) & (FREQS < hi)].sum(1) / spec_tot[:, 0] for lo, hi in BANDS]
        win = TARGET_HZ // 2
        mov = np.lib.stride_tricks.sliding_window_view(motion, win, axis=1).mean(-1)
        feats += [sub_std.mean(1), sub_std.max(1), sub_std.std(1),
                  s.std(1), np.ptp(s, 1), np.nan_to_num(skew(s, 1)), np.nan_to_num(kurtosis(s, 1)),
                  np.abs(np.diff(s, axis=1)).max(1), np.abs(np.diff(s, axis=1)).mean(1),
                  motion.mean(1), mov.max(1), mov.argmax(1) / mov.shape[1],
                  G.std(axis=2).std(1), G.std(axis=2).max(1),
                  np.nan_to_num(skew(motion, 1)), (motion > motion.mean(1, keepdims=True) * 3).mean(1),
                  *bands]
    return np.stack(feats, axis=1)

def feats_for(idx, chunk=512):
    return np.concatenate([handcrafted(X[idx[i:i + chunk]]) for i in range(0, len(idx), chunk)])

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
    x = layers.AveragePooling1D(2)(inp)               # 250 -> 125 tokens
    x = layers.Conv1D(d, 1)(x)                        # project 232 features -> d
    x = PositionEmbedding(shape[0] // 2, d)(x)
    for _ in range(blocks):
        a = layers.MultiHeadAttention(heads, d // heads, dropout=0.1)(x, x)
        x = layers.LayerNormalization()(x + a)
        f = layers.Dense(2 * d, activation="gelu")(x)
        x = layers.LayerNormalization()(x + layers.Dense(d)(f))
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.3)(x)
    return keras.Model(inp, layers.Dense(2, activation="softmax")(x), name="small_transformer")

BUILDERS = {"cnn": build_cnn, "cnn_lstm": build_cnn_lstm, "transformer": build_transformer}
for k, b in BUILDERS.items():
    print(f"{k:12s} params = {b(X.shape[1:]).count_params():,}")
""")

md(r"""
## 6. Train and evaluate (E1)

Training uses Adam (lr 1e-3), class-weighted cross-entropy (falls ≈ 41% of clips), early stopping on validation loss (patience 8, from epoch 10, since BatchNorm makes the first epochs noisy), and halves the learning rate on plateaus.

**Metrics:**
- Accuracy and macro-F1
- **Sensitivity:** the share of falls detected
- **False-alarm rate:** the share of non-falls flagged as falls
""")

code(r"""
def score(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return dict(acc=accuracy_score(y_true, y_pred) * 100,
                f1=f1_score(y_true, y_pred, average="macro") * 100,
                sensitivity=tp / max(tp + fn, 1) * 100,
                false_alarm=fp / max(fp + tn, 1) * 100)

def as_float(idx):
    return np.asarray(X[idx], dtype=np.float32)

results, predictions = [], {}
tr, va = splits["train"], splits["val"]
cw = dict(enumerate(compute_class_weight("balanced", classes=np.array([0, 1]), y=y[tr])))

# ---- random forest ----
if "rf" in MODELS:
    t0 = time.time()
    F = {k: feats_for(v) for k, v in splits.items()}
    print(f"handcrafted features: {F['train'].shape[1]} per clip ({time.time()-t0:.0f}s)")
    for seed in SEEDS:
        t0 = time.time()
        rf = RandomForestClassifier(n_estimators=100 if FAST_MODE else 400, class_weight="balanced",
                                    n_jobs=-1, random_state=seed).fit(F["train"], y[tr])
        fit_s = time.time() - t0
        for sp in EVAL_SPLITS:
            p = rf.predict(F[sp])
            predictions[("rf", seed, sp)] = p
            results.append(dict(model="rf", seed=seed, split=sp, params=np.nan, train_s=fit_s, **score(y[splits[sp]], p)))
        print(f"rf seed {seed}: test F1 = {results[-len(EVAL_SPLITS)]['f1']:.2f}")

# ---- neural models ----
Xtr, Xva = as_float(tr), as_float(va)
for name in [m for m in MODELS if m in BUILDERS]:
    for seed in SEEDS:
        keras.utils.set_random_seed(seed)
        model = BUILDERS[name](X.shape[1:])
        model.compile(optimizer=keras.optimizers.Adam(1e-3),
                      loss="sparse_categorical_crossentropy", metrics=["accuracy"])
        cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True,
                                             start_from_epoch=0 if FAST_MODE else 10),
               keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3)]
        t0 = time.time()
        hist = model.fit(Xtr, y[tr], validation_data=(Xva, y[va]), epochs=EPOCHS, batch_size=BATCH,
                         class_weight=cw, callbacks=cbs, verbose=0)
        fit_s = time.time() - t0
        for sp in EVAL_SPLITS:
            p = model.predict(as_float(splits[sp]), batch_size=256, verbose=0).argmax(1)
            predictions[(name, seed, sp)] = p
            results.append(dict(model=name, seed=seed, split=sp, params=model.count_params(), train_s=fit_s,
                                **score(y[splits[sp]], p)))
        r = results[-len(EVAL_SPLITS)]
        print(f"{name:12s} seed {seed}: {len(hist.history['loss'])} epochs, {fit_s:.0f}s, "
              f"test acc {r['acc']:.2f}  F1 {r['f1']:.2f}  sens {r['sensitivity']:.1f}  FA {r['false_alarm']:.1f}")
        if name == "cnn":
            model.save(os.path.join(WORK_DIR, f"cnn_seed{seed}.keras"))   # reused in E3 (INT8)
        keras.backend.clear_session()

res = pd.DataFrame(results)
res.to_csv(os.path.join(WORK_DIR, "results_E1_raw.csv"), index=False)
""")

md(r"""
## 7. Results table (paper Table I, random-split columns)
""")

code(r"""
NAMES = {"rf": "Random forest (handcrafted)", "cnn": "Compact 1D-CNN (ours)",
         "cnn_lstm": "CNN-LSTM", "transformer": "Small Transformer"}
agg = res.groupby(["split", "model"]).agg(
    params=("params", "first"),
    **{f"{m}_{s}": (m, s) for m in ["acc", "f1", "sensitivity", "false_alarm"] for s in ["mean", "std"]},
    train_s=("train_s", "mean")).reset_index()

def fmt(r, m):
    return f"{r[m+'_mean']:.2f} ± {r[m+'_std']:.2f}" if not np.isnan(r[m + "_std"]) else f"{r[m+'_mean']:.2f}"

table = pd.DataFrame({
    "split": agg["split"],
    "model": agg["model"].map(NAMES),
    "params": agg["params"].map(lambda v: "—" if np.isnan(v) else f"{int(v):,}"),
    "accuracy (%)": [fmt(r, "acc") for _, r in agg.iterrows()],
    "macro-F1 (%)": [fmt(r, "f1") for _, r in agg.iterrows()],
    "sensitivity (%)": [fmt(r, "sensitivity") for _, r in agg.iterrows()],
    "false alarms (%)": [fmt(r, "false_alarm") for _, r in agg.iterrows()],
    "train time (s)": agg["train_s"].round(0).astype(int),
})
order = {k: i for i, k in enumerate(NAMES.values())}
table = table.sort_values(["split", "model"], key=lambda s: s.map(order) if s.name == "model" else s)
table.to_csv(os.path.join(WORK_DIR, "results_E1.csv"), index=False)
display(table[table.split == "test"].drop(columns="split").reset_index(drop=True))
if len(EVAL_SPLITS) > 1:
    print("By difficulty tier (macro-F1 %):")
    display(agg.pivot(index="model", columns="split", values="f1_mean").rename(index=NAMES).round(2))
print("Published CSI-Bench baselines on this split: 92.2-94.9% accuracy (MLP ... LSTM).")
""")

code(r"""
# Figures: F1 by model (with published baseline band) + confusion matrices for the compact CNN
t = agg[agg.split == "test"].set_index("model").reindex([m for m in NAMES if m in MODELS])
fig, ax = plt.subplots(figsize=(6.5, 3.4))
ax.axhspan(92.2, 94.9, color="0.85", label="CSI-Bench published baselines (acc.)")
ax.bar([NAMES[m] for m in t.index], t["f1_mean"], yerr=t["f1_std"].fillna(0), capsize=4,
       color=["#9aa5b1" if m != "cnn" else "#2f6fde" for m in t.index])
ax.set_ylabel("macro-F1 (%)"); ax.set_ylim(max(0, t["f1_mean"].min() - 10), 100)
ax.legend(loc="lower right", fontsize=8); plt.xticks(rotation=15, ha="right")
ax.set_title("E1: fall detection on the official random split")
plt.savefig(os.path.join(WORK_DIR, "fig_E1_f1.png"), dpi=200, bbox_inches="tight"); plt.show()

if ("cnn", SEEDS[0], "test") in predictions:
    p = predictions[("cnn", SEEDS[0], "test")]
    ConfusionMatrixDisplay(confusion_matrix(y[splits["test"]], p), display_labels=["non-fall", "fall"]).plot(cmap="Blues")
    plt.title("Compact 1D-CNN, random split (seed 0)")
    plt.savefig(os.path.join(WORK_DIR, "fig_E1_cm_cnn.png"), dpi=200, bbox_inches="tight"); plt.show()

print("Saved to", os.path.abspath(WORK_DIR), ":", sorted(os.listdir(WORK_DIR)))
""")

md(r"""
## 8. What to record for the paper

- [ ] Section 2: the **environment × class table**. If every environment has both classes, E2 (leave-one-environment-out) is possible. Otherwise switch to leave-one-user-out.
- [ ] Table I (random-split columns): copy the `test` rows from `results_E1.csv`.
- [ ] Fig. 2: `fig_csi_examples.png`. Fig. 4 (left): `fig_E1_cm_cnn.png`.
- [ ] Compare our numbers with the published 92.2–94.9% accuracy. Note that our CNN has far fewer parameters than ResNet-18.

**Next notebook (E2):** reuse the cached `fall_X_50hz.npy` and `meta`. Loop over the environments, training on all but one and testing on the held-out room.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={
    "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
    "language_info": {"name": "python"},
    "accelerator": "GPU"})
nbf.write(nb, OUT)
print("wrote", OUT, len(cells), "cells")
