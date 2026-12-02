"""Builds wifi_fall_E2/E3/E4 notebooks, reusing the data cells of wifi_fall_E1.ipynb."""
import sys, os
import nbformat as nbf

OUT_DIR = sys.argv[1]
e1 = nbf.read(os.path.join(OUT_DIR, "wifi_fall_E1.ipynb"), as_version=4)
src = lambda i: e1.cells[i].source
# E1 cell indices: 1 config, 2 imports, 4 locate data, 6 metadata, 8 preprocess, 11 splits, 13 models
CONFIG, IMPORTS, LOCATE, META, PREP, SPLITS, MODELS_CELL = 1, 2, 4, 6, 8, 11, 13

RUN_HELP = r"""
### How to run on Kaggle
1. **Import Notebook**, then **Add Input → CSI-Bench** (guozhenjennzhu), exactly as for E1.
2. *(Optional, saves time)* Also use **Add Input → Your Work → Notebook Output Files** to add the output of your earlier experiment notebooks (E1{extra}). This notebook then reuses their cached data and models instead of recomputing them.
3. Choose **Accelerator → GPU**, then **Run All**. Set `FAST_MODE = True` in the first code cell for a quick smoke test.
"""

IMPORT_PREV = r"""
# Reuse outputs of earlier notebooks (Kaggle: add them via Add Input -> Your Work -> Notebook Output Files)
PREV_PATTERNS = ["results_E1_raw.csv", "results_E2_raw.csv", "fall_X_*.npy", "fall_meta_*.csv",
                 "cnn_seed*.keras", "e2_cnn_heldout_*.keras"]
def import_previous_outputs(root="/kaggle/input"):
    if not os.path.isdir(root):
        return
    for d in sorted(os.listdir(root)):
        d = os.path.join(root, d)
        if os.path.isdir(os.path.join(d, "FallDetection")) or "csi-bench" in d.lower():
            continue                                   # skip the 81 GB dataset itself
        for pat in PREV_PATTERNS:
            for f in glob.glob(os.path.join(d, "**", pat), recursive=True):
                dst = os.path.join(WORK_DIR, os.path.basename(f))
                if not os.path.exists(dst):
                    shutil.copy(f, dst)
                    print("imported", f)
import_previous_outputs()
print("work dir:", sorted(os.listdir(WORK_DIR)))
"""

HELPERS = r"""
def score(y_true, y_pred):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return dict(acc=accuracy_score(y_true, y_pred) * 100,
                f1=f1_score(y_true, y_pred, average="macro", labels=[0, 1], zero_division=0) * 100,
                sensitivity=tp / max(tp + fn, 1) * 100,
                false_alarm=fp / max(fp + tn, 1) * 100)

def as_float(idx, Xs=None):
    return np.asarray((X if Xs is None else Xs)[idx], dtype=np.float32)

def fit_nn(name, Xtr, ytr, Xva, yva, seed):
    keras.utils.set_random_seed(seed)
    model = BUILDERS[name](Xtr.shape[1:])
    model.compile(optimizer=keras.optimizers.Adam(1e-3),
                  loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    cw = (dict(enumerate(compute_class_weight("balanced", classes=np.array([0, 1]), y=ytr)))
          if len(np.unique(ytr)) == 2 else None)
    cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True,
                                         start_from_epoch=0 if FAST_MODE else 10),
           keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3)]
    t0 = time.time()
    model.fit(Xtr, ytr, validation_data=(Xva, yva), epochs=EPOCHS, batch_size=BATCH,
              class_weight=cw, callbacks=cbs, verbose=0)
    return model, time.time() - t0

def predict(model, Xs):
    return model.predict(Xs, batch_size=256, verbose=0).argmax(1)

NAMES = {"rf": "Random forest (handcrafted)", "cnn": "Compact 1D-CNN (ours)",
         "cnn_lstm": "CNN-LSTM", "transformer": "Small Transformer"}
ESP = (meta["n_feat"] <= 64).to_numpy() | meta["device"].astype(str).str.lower().str.contains("esp").to_numpy()
print("ESP32 clips:", int(ESP.sum()), "| other device clips:", int((~ESP).sum()))
"""


def build(name, title, intro, override, body, extra_prev=""):
    cells = [nbf.v4.new_markdown_cell((intro + RUN_HELP.replace("{extra}", extra_prev)).strip()),
             nbf.v4.new_code_cell(src(CONFIG)),
             nbf.v4.new_code_cell(override.strip()),
             nbf.v4.new_code_cell(src(IMPORTS)),
             nbf.v4.new_code_cell(IMPORT_PREV.strip()),
             nbf.v4.new_markdown_cell("## Data (same pipeline as E1)"),
             nbf.v4.new_code_cell(src(LOCATE)),
             nbf.v4.new_code_cell(src(META)),
             nbf.v4.new_code_cell(src(PREP)),
             nbf.v4.new_code_cell(src(SPLITS)),
             nbf.v4.new_code_cell(src(MODELS_CELL)),
             nbf.v4.new_code_cell(HELPERS.strip())]
    for kind, s in body:
        cells.append(nbf.v4.new_markdown_cell(s.strip()) if kind == "md" else nbf.v4.new_code_cell(s.strip()))
    nb = nbf.v4.new_notebook(cells=cells, metadata=e1.metadata)
    path = os.path.join(OUT_DIR, name)
    nbf.write(nb, path)
    print("wrote", path, len(cells), "cells")


# ------------------------------------------------------------------ E2
build("wifi_fall_E2.ipynb", "E2", r"""
# WiFi CSI Fall Detection — Experiment E2 (unseen rooms)

**Question:** how much accuracy is lost when the detector is tested in a room it never saw during training?

**Protocol: leave-one-environment-out.** For each of the rooms (E21–E26), train on all other rooms, using 15% of them for validation, and test on the held-out room. The rotation covers every room and repeats over 3 seeds. The same four models as in E1 are compared.

**Outputs:**
- `results_E2_raw.csv`: per room, model and seed
- `table1_full.csv`: paper Table I, both columns plus the gap
- `fig_E2_per_room.png`
- `e2_cnn_heldout_<room>.keras`: one CNN per room, which E3 quantizes for unseen-room testing and the demo
""", r"""
# E2 settings
MODELS = ["rf", "cnn", "cnn_lstm", "transformer"]
# Seeds for the baselines (the compact CNN always uses all SEEDS). 1 seed for baselines saves ~2/3 of the time.
SEEDS_OTHER = SEEDS[:1] if os.environ.get("ONE_SEED_BASELINES") == "1" else SEEDS
""", [
("md", "## Leave-one-environment-out training"),
("code", r"""
from sklearn.model_selection import train_test_split
envs = sorted(meta["env"].dropna().astype(str).unique())
env_arr = meta["env"].astype(str).to_numpy()
print("rooms:", envs)

F_all = feats_for(np.arange(len(y))) if "rf" in MODELS else None
rows, pred_rows = [], []
for env in envs:
    te = np.flatnonzero(env_arr == env)
    rest = np.flatnonzero(env_arr != env)
    tr, va = train_test_split(rest, test_size=0.15, stratify=y[rest], random_state=0)
    print(f"\n=== held-out room {env}: train {len(tr)}, val {len(va)}, test {len(te)} (falls {y[te].mean():.0%})")
    Xtr, Xva, Xte = as_float(tr), as_float(va), as_float(te)
    for name in MODELS:
        for seed in (SEEDS if name == "cnn" else SEEDS_OTHER):
            if name == "rf":
                t0 = time.time()
                rf = RandomForestClassifier(n_estimators=100 if FAST_MODE else 400, class_weight="balanced",
                                            n_jobs=-1, random_state=seed).fit(F_all[tr], y[tr])
                p, fit_s, params = rf.predict(F_all[te]), time.time() - t0, np.nan
            else:
                model, fit_s = fit_nn(name, Xtr, y[tr], Xva, y[va], seed)
                p, params = predict(model, Xte), model.count_params()
                if name == "cnn" and seed == SEEDS[0]:
                    model.save(os.path.join(WORK_DIR, f"e2_cnn_heldout_{env}.keras"))
                keras.backend.clear_session()
            r = dict(model=name, seed=seed, env=env, n_test=len(te), n_fall=int(y[te].sum()), params=params,
                     train_s=fit_s, **score(y[te], p))
            rows.append(r)
            pred_rows += [dict(model=name, seed=seed, env=env, idx=int(i), y=int(t), p=int(q)) for i, t, q in zip(te, y[te], p)]
            print(f"  {name:12s} seed {seed}: acc {r['acc']:.1f}  sens {r['sensitivity']:.1f}  FA {r['false_alarm']:.1f}  ({fit_s:.0f}s)")
    pd.DataFrame(rows).to_csv(os.path.join(WORK_DIR, "results_E2_raw.csv"), index=False)        # checkpoint per room
    pd.DataFrame(pred_rows).to_csv(os.path.join(WORK_DIR, "predictions_E2.csv"), index=False)
e2, preds = pd.DataFrame(rows), pd.DataFrame(pred_rows)
"""),
("md", r"""
## Results: pooled over all held-out rooms (paper Table I)

Some rooms contain only one class. E26 has no falls, and the HP-device clips in E22 are almost all falls. Per-room F1 is therefore undefined or misleading. The main metric **pools the predictions from all six held-out rooms**, so every clip is predicted by a model that never saw its room, and computes F1 once per seed. Per-room accuracy is shown as well.
"""),
("code", r"""
pooled = (preds.groupby(["model", "seed"]).apply(lambda d: pd.Series(score(d["y"], d["p"])))
          .reset_index())
e2_sum = pooled.groupby("model")[["acc", "f1", "sensitivity", "false_alarm"]].agg(["mean", "std"])
e1_path = os.path.join(WORK_DIR, "results_E1_raw.csv")
e1 = (pd.read_csv(e1_path).query("split == 'test'").groupby("model")[["acc", "f1"]].agg(["mean", "std"])
      if os.path.exists(e1_path) else None)
if e1 is None:
    print("results_E1_raw.csv not found -> run E1 (or add its output as Input) to get the random-split column")

pm = lambda d, m, k: f"{d.loc[m, (k, 'mean')]:.2f} ± {np.nan_to_num(d.loc[m, (k, 'std')]):.2f}"
params = e2.groupby("model")["params"].first()
table1 = []
for m in [m for m in NAMES if m in MODELS]:
    row = {"Model": NAMES[m], "Params": "—" if np.isnan(params[m]) else f"{int(params[m]):,}"}
    if e1 is not None and m in e1.index:
        row["F1, random split (%)"] = pm(e1, m, "f1")
    row["F1, unseen rooms (%)"] = pm(e2_sum, m, "f1")
    if e1 is not None and m in e1.index:
        row["Gap (points)"] = f"{e1.loc[m, ('f1','mean')] - e2_sum.loc[m, ('f1','mean')]:.2f}"
    row["Sensitivity, unseen (%)"] = f"{e2_sum.loc[m, ('sensitivity','mean')]:.1f}"
    row["False alarms, unseen (%)"] = f"{e2_sum.loc[m, ('false_alarm','mean')]:.1f}"
    table1.append(row)
table1 = pd.DataFrame(table1)
table1.to_csv(os.path.join(WORK_DIR, "table1_full.csv"), index=False)
pooled.to_csv(os.path.join(WORK_DIR, "results_E2_pooled.csv"), index=False)
display(table1)

per_room = e2.groupby(["model", "env"])[["acc", "sensitivity", "false_alarm", "n_test", "n_fall"]].mean().reset_index()
print("Per-room accuracy (%), mean over seeds:")
display(per_room.pivot(index="model", columns="env", values="acc").rename(index=NAMES).round(1))
per_room.to_csv(os.path.join(WORK_DIR, "results_E2_per_room.csv"), index=False)
"""),
("code", r"""
# Figure 3: per-room accuracy for each model (n = clips in the held-out room)
models = [m for m in NAMES if m in MODELS]
colors = {"rf": "#b8c0c8", "cnn": "#2f6fde", "cnn_lstm": "#7d8a96", "transformer": "#4d5964"}
w = 0.8 / len(models)
fig, ax = plt.subplots(figsize=(8, 3.6))
for i, m in enumerate(models):
    v = per_room[per_room.model == m].set_index("env").reindex(envs)["acc"]
    ax.bar(np.arange(len(envs)) + (i - (len(models) - 1) / 2) * w, v, w, label=NAMES[m], color=colors[m])
if e1 is not None and "cnn" in e1.index:
    ax.axhline(e1.loc["cnn", ("acc", "mean")], color="#2f6fde", ls="--", lw=1, label="CNN, random split (E1)")
n_by_env = meta.groupby(meta["env"].astype(str)).size()
ax.set_xticks(np.arange(len(envs)), [f"{e}\nn={n_by_env.get(e, 0)}" for e in envs])
ax.set_xlabel("held-out room"); ax.set_ylabel("accuracy (%)"); ax.set_ylim(0, 100)
ax.legend(fontsize=7, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
plt.savefig(os.path.join(WORK_DIR, "fig_E2_per_room.png"), dpi=200, bbox_inches="tight"); plt.show()
"""),
("md", r"""
## Shortcut check: can the room alone predict a fall?

In CSI-Bench the share of falls differs a lot between rooms. If a model can recognise the room from the CSI, it can score well on the random split without learning what a fall looks like. Two numbers test this:
1. **Room-only baseline:** predict each clip's label as the majority label of its room. This uses no CSI at all.
2. **Room recognisability:** how accurately a random forest identifies the room from the CSI features (5-fold cross-validation).
"""),
("code", r"""
from sklearn.model_selection import cross_val_score, StratifiedKFold
maj = meta.groupby("env")["y"].agg(lambda s: int(s.mean() >= 0.5))
room_only = meta["env"].map(maj).to_numpy()
ro = score(y, room_only)
te_idx = splits["test"]
ro_test = score(y[te_idx], room_only[te_idx])
print(f"Room-only baseline (no CSI): accuracy {ro['acc']:.1f}% overall, {ro_test['acc']:.1f}% on the official test split "
      f"(macro-F1 {ro_test['f1']:.1f}%)")
F_room = F_all if F_all is not None else feats_for(np.arange(len(y)))
cv = StratifiedKFold(5, shuffle=True, random_state=0)
room_acc = cross_val_score(RandomForestClassifier(200, n_jobs=-1, random_state=0), F_room, env_arr, cv=cv).mean() * 100
print(f"Room recognised from CSI features with {room_acc:.1f}% accuracy (chance = {100 * pd.Series(env_arr).value_counts(normalize=True).max():.1f}% majority)")
pd.DataFrame([dict(room_only_acc_all=ro["acc"], room_only_acc_test=ro_test["acc"], room_only_f1_test=ro_test["f1"],
                   room_from_csi_acc=room_acc)]).to_csv(os.path.join(WORK_DIR, "shortcut_check.csv"), index=False)
"""),
("md", r"""
## What to record for the paper
- [ ] Table I: `table1_full.csv` (random split, unseen room, gap).
- [ ] Fig. 3: `fig_E2_per_room.png`. Name the hardest room and look up its layout (NLoS, fan) in the metadata to explain why.
- [ ] Discussion: is the gap larger for the bigger models (overfitting to rooms) or for the compact CNN?
- [ ] Keep `e2_cnn_heldout_*.keras`. E3 needs these files.
"""),
])

# ------------------------------------------------------------------ E3
build("wifi_fall_E3.ipynb", "E3", r"""
# WiFi CSI Fall Detection — Experiment E3 (INT8 edge deployment)

**Question:** what does compressing the compact 1D-CNN to 8-bit integers for an edge device cost?

For each trained CNN, the notebook:
- converts it to **TFLite FP32** and **TFLite full-INT8**, using post-training quantization calibrated on 200 training clips
- measures **model size** (kB) and **single-thread latency per 5 s window** on this CPU, as a proxy for a Raspberry-Pi-class gateway (say this in the paper)
- measures accuracy on the official test set (CNNs from E1) and on **unseen rooms** (per-room CNNs from E2)

**Outputs:**
- `table2_edge.csv`: paper Table II
- `cnn_int8.tflite`: the deployable model
- `demo_model_int8.tflite` and `demo_clips.npz`: for the seminar demo, from a model that never saw the demo room
""", r"""
# E3 settings
N_CALIB = 50 if FAST_MODE else 200      # clips used to calibrate INT8 ranges
N_LAT   = 50 if FAST_MODE else 300      # timed single-window inferences
MODELS = ["cnn"]
""", [
("md", "## Conversion and TFLite evaluation helpers"),
("code", r"""
import tempfile, contextlib, io

def to_tflite(model, calib, int8):
    d = tempfile.mkdtemp()
    with contextlib.redirect_stdout(io.StringIO()):
        model.export(d)                   # Keras 3 -> SavedModel (silenced)
    conv = tf.lite.TFLiteConverter.from_saved_model(d)
    if int8:
        conv.optimizations = [tf.lite.Optimize.DEFAULT]
        conv.representative_dataset = lambda: ([c[None].astype(np.float32)] for c in calib)
        conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        conv.inference_input_type = tf.int8
        conv.inference_output_type = tf.int8
    return conv.convert()

class TFLiteModel:
    def __init__(self, blob):
        self.it = tf.lite.Interpreter(model_content=blob, num_threads=1)
        self.it.allocate_tensors()
        self.inp, self.out = self.it.get_input_details()[0], self.it.get_output_details()[0]
    def _quant(self, x):
        if self.inp["dtype"] == np.int8:
            s, z = self.inp["quantization"]
            return np.clip(np.round(x / s + z), -128, 127).astype(np.int8)
        return x.astype(np.float32)
    def logits(self, x):
        self.it.set_tensor(self.inp["index"], self._quant(x[None]))
        self.it.invoke()
        return self.it.get_tensor(self.out["index"])[0]
    def predict(self, Xs):
        return np.array([int(np.argmax(self.logits(x))) for x in Xs])
    def latency_ms(self, x, n=N_LAT):
        for _ in range(10):
            self.logits(x)
        t = []
        for _ in range(n):
            t0 = time.perf_counter(); self.logits(x); t.append(time.perf_counter() - t0)
        return float(np.median(t) * 1e3)

def calib_set(idx, seed=0):
    rng = np.random.default_rng(seed)
    return as_float(rng.choice(idx, min(N_CALIB, len(idx)), replace=False))
"""),
("md", "## (a) CNNs from E1: official random split"),
("code", r"""
tr, va = splits["train"], splits["val"]
cnn_paths = sorted(glob.glob(os.path.join(WORK_DIR, "cnn_seed*.keras")))
if not cnn_paths:
    print("No E1 CNNs found -> training one now (seed 0) on the official split")
    m, _ = fit_nn("cnn", as_float(tr), y[tr], as_float(va), y[va], 0)
    m.save(os.path.join(WORK_DIR, "cnn_seed0.keras")); cnn_paths = [os.path.join(WORK_DIR, "cnn_seed0.keras")]

rows, agree = [], []
calib = calib_set(tr)
for path in cnn_paths:
    seed = int(re.search(r"seed(\d+)", path).group(1))
    model = keras.models.load_model(path)
    blobs = {"FP32": to_tflite(model, calib, False), "INT8": to_tflite(model, calib, True)}
    preds = {}
    for ver, blob in blobs.items():
        tfl = TFLiteModel(blob)
        lat = tfl.latency_ms(as_float(splits["test"][:1])[0])
        for sp in EVAL_SPLITS:
            p = tfl.predict(as_float(splits[sp]))
            preds[(ver, sp)] = p
            rows.append(dict(version=ver, seed=seed, split=sp, size_kB=len(blob) / 1024, latency_ms=lat,
                             params=model.count_params(), **score(y[splits[sp]], p)))
        if seed == 0 and ver == "INT8":
            open(os.path.join(WORK_DIR, "cnn_int8.tflite"), "wb").write(blob)
    agree.append((preds[("FP32", "test")] == preds[("INT8", "test")]).mean() * 100)
    print(f"seed {seed}: FP32 {len(blobs['FP32'])/1024:.0f} kB -> INT8 {len(blobs['INT8'])/1024:.0f} kB, "
          f"FP32/INT8 prediction agreement {agree[-1]:.1f}%")
    keras.backend.clear_session()
e3 = pd.DataFrame(rows)
e3.to_csv(os.path.join(WORK_DIR, "results_E3_raw.csv"), index=False)
"""),
("md", "## (b) Per-room CNNs from E2: unseen rooms after INT8"),
("code", r"""
env_arr = meta["env"].astype(str).to_numpy()
room_rows, demo = [], None
fold_paths = sorted(glob.glob(os.path.join(WORK_DIR, "e2_cnn_heldout_*.keras")))
if not fold_paths:
    print("No E2 models found -> run E2 first (or add its output as Input). Skipping unseen-room columns.")
for path in fold_paths:
    env = re.search(r"heldout_(.+)\.keras", path).group(1)
    te, rest = np.flatnonzero(env_arr == env), np.flatnonzero(env_arr != env)
    if len(te) == 0:
        continue
    model = keras.models.load_model(path)
    for ver, int8 in [("FP32", False), ("INT8", True)]:
        blob = to_tflite(model, calib_set(rest), int8)
        p = TFLiteModel(blob).predict(as_float(te))
        room_rows.append(dict(version=ver, env=env, n_test=len(te), **score(y[te], p)))
        if int8 and (demo is None or len(te) > demo[2]):
            demo = (env, blob, len(te))
    keras.backend.clear_session()
rooms = pd.DataFrame(room_rows)
if len(rooms):
    display(rooms.pivot(index="env", columns="version", values="f1").round(2))
"""),
("md", "## Table II: edge deployment"),
("code", r"""
t = e3[e3.split == "test"].groupby("version").agg(
    size_kB=("size_kB", "mean"), latency_ms=("latency_ms", "median"),
    f1=("f1", "mean"), f1_sd=("f1", "std"), sens=("sensitivity", "mean"), fa=("false_alarm", "mean"))
table2 = pd.DataFrame({
    "Model version": ["1D-CNN, " + v for v in t.index],
    "Size (kB)": t["size_kB"].round(1),
    "Latency (ms / 5 s window)": t["latency_ms"].round(2),
    "F1, random split (%)": [f"{a:.2f} ± {np.nan_to_num(b):.2f}" for a, b in zip(t["f1"], t["f1_sd"])],
    "Sensitivity (%)": t["sens"].round(1),
    "False alarms (%)": t["fa"].round(1),
})
if len(rooms):
    table2["F1, unseen rooms (%)"] = rooms.groupby("version")["f1"].mean().reindex(t.index).round(2).to_numpy()
table2.to_csv(os.path.join(WORK_DIR, "table2_edge.csv"), index=False)
display(table2)
print(f"FP32 vs INT8 identical predictions on the test set: {np.mean(agree):.1f}%")
print(f"Latency measured single-threaded on: {os.cpu_count()} -core host CPU ({__import__('platform').processor() or 'unknown'})")
"""),
("code", r"""
# Seminar demo files: an INT8 model that never saw room `demo_env`, plus clips from that room
if demo is not None:
    demo_env, blob, _ = demo
    idx = np.flatnonzero(env_arr == demo_env)
    rng = np.random.default_rng(0)
    pick = np.concatenate([rng.permutation(idx[y[idx] == c])[:10] for c in (0, 1)])
    pick = rng.permutation(pick)
    open(os.path.join(WORK_DIR, "demo_model_int8.tflite"), "wb").write(blob)
    np.savez_compressed(os.path.join(WORK_DIR, "demo_clips.npz"), X=np.asarray(X[pick], dtype=np.float16),
                        y=y[pick], act=np.array(meta.loc[pick, "act"].astype(str).tolist(), dtype="U32"),
                        env=np.array(str(demo_env)), hz=np.array(TARGET_HZ))
    print(f"demo: room {demo_env}, {len(pick)} clips ({int(y[pick].sum())} falls) -> demo_clips.npz + demo_model_int8.tflite")
"""),
("md", r"""
## What to record for the paper
- [ ] Table II: `table2_edge.csv`. State the CPU used for latency, and that it approximates an edge gateway.
- [ ] The FP32 vs INT8 agreement rate (one sentence in Section V).
- [ ] Download `demo_model_int8.tflite`, `demo_clips.npz` and `cnn_int8.tflite` for the seminar demo (`demo_fall_alert.py`).
"""),
], extra_prev=" and E2")

# ------------------------------------------------------------------ E4
build("wifi_fall_E4.ipynb", "E4", r"""
# WiFi CSI Fall Detection — Experiment E4 (ablations: sampling rate, antennas, cheap ESP32 node)

**Question:** which design choices matter, and is a ~$10 ESP32 node enough?

All rows use the compact 1D-CNN with 3 seeds.

| Config | Rate | Input | Train → Test |
| --- | --- | --- | --- |
| A | 100 Hz | 4 links (232) | official split |
| B | 50 Hz | 4 links (232) | official split (= E1 setting) |
| C | 50 Hz | 1 link (first 58 subcarriers) | official split |
| D | 50 Hz | 1 link | train on HP clips only → test on HP test clips **and on all ESP32 clips** (cross-device) |
| E | 50 Hz | 1 link | ESP32 clips only, stratified 70/15/15 (if there are enough) |

ESP32 clips have 64 subcarriers on 1 link. We use the first 58 so that the input matches the HP link width. This is a simple alignment, and it is a limitation to mention. The ESP32's true sampling rate may also differ from 100 Hz (check the metadata).

**Outputs:** `table4_ablation.csv` and `fig_E4_ablation.png`.
""", r"""
# E4 settings: preprocess at 100 Hz once; 50 Hz inputs are derived by taking every 2nd step
TARGET_HZ = 100
MODELS = ["cnn"]
""", [
("md", "## Configurations"),
("code", r"""
from sklearn.model_selection import train_test_split
X100 = X                                    # (N, 500, 232) at 100 Hz
def view(idx, hz, n_feat):
    return np.asarray(X100[idx][:, ::(100 // hz), :n_feat], dtype=np.float32)

tr, va, te = splits["train"], splits["val"], splits["test"]
nxp = ~ESP
in_ = lambda idx, mask: idx[mask[idx]]
CONFIGS = [
    dict(key="A", name="100 Hz, 4 links", hz=100, nf=232, tr=tr, va=va, tests={"test": te}),
    dict(key="B", name="50 Hz, 4 links (E1)", hz=50, nf=232, tr=tr, va=va, tests={"test": te}),
    dict(key="C", name="50 Hz, 1 link", hz=50, nf=58, tr=tr, va=va, tests={"test": te}),
    dict(key="D", name="HP-trained, 1 link", hz=50, nf=58, tr=in_(tr, nxp), va=in_(va, nxp),
         tests={"HP test": in_(te, nxp), "ESP32 (all clips)": np.flatnonzero(ESP)}),
]
esp_idx = np.flatnonzero(ESP)
if len(esp_idx) >= 60 and len(np.unique(y[esp_idx])) == 2:
    e_tr, e_tmp = train_test_split(esp_idx, test_size=0.30, stratify=y[esp_idx], random_state=0)
    e_va, e_te = train_test_split(e_tmp, test_size=0.50, stratify=y[e_tmp], random_state=0)
    CONFIGS.append(dict(key="E", name="ESP32-only, 1 link", hz=50, nf=58, tr=e_tr, va=e_va,
                        tests={"ESP32 test": e_te}))
else:
    print(f"Config E skipped: {len(esp_idx)} ESP32 clips, classes {np.unique(y[esp_idx])}")
for c in CONFIGS:
    print(c["key"], c["name"], "| train", len(c["tr"]), "| tests", {k: len(v) for k, v in c["tests"].items()})
"""),
("code", r"""
rows = []
for c in CONFIGS:
    Xtr, Xva = view(c["tr"], c["hz"], c["nf"]), view(c["va"], c["hz"], c["nf"])
    for seed in SEEDS:
        model, fit_s = fit_nn("cnn", Xtr, y[c["tr"]], Xva, y[c["va"]], seed)
        for tname, tidx in c["tests"].items():
            if len(tidx) == 0:
                continue
            p = predict(model, view(tidx, c["hz"], c["nf"]))
            rows.append(dict(config=c["key"], setting=c["name"], test=tname, seed=seed, n_test=len(tidx),
                             input_shape=f"{Xtr.shape[1]}x{Xtr.shape[2]}", params=model.count_params(),
                             train_s=fit_s, **score(y[tidx], p)))
            print(f"{c['key']} seed {seed} | {tname:18s} F1 {rows[-1]['f1']:.2f}  sens {rows[-1]['sensitivity']:.1f}  FA {rows[-1]['false_alarm']:.1f}")
        keras.backend.clear_session()
e4 = pd.DataFrame(rows)
e4.to_csv(os.path.join(WORK_DIR, "results_E4_raw.csv"), index=False)
"""),
("md", "## Table and figure"),
("code", r"""
g = e4.groupby(["config", "setting", "test", "input_shape", "params"]).agg(
    f1=("f1", "mean"), f1_sd=("f1", "std"), sens=("sensitivity", "mean"), fa=("false_alarm", "mean"),
    n_test=("n_test", "first")).reset_index()
table4 = pd.DataFrame({
    "Config": g["config"], "Setting": g["setting"], "Tested on": g["test"], "Input (T x F)": g["input_shape"],
    "Params": g["params"].map(lambda v: f"{int(v):,}"), "Test clips": g["n_test"],
    "F1 (%)": [f"{a:.2f} ± {np.nan_to_num(b):.2f}" for a, b in zip(g["f1"], g["f1_sd"])],
    "Sensitivity (%)": g["sens"].round(1), "False alarms (%)": g["fa"].round(1)})
table4.to_csv(os.path.join(WORK_DIR, "table4_ablation.csv"), index=False)
display(table4)

lab = g["config"] + ": " + g["setting"] + "\n→ " + g["test"]
fig, ax = plt.subplots(figsize=(7, 0.55 * len(g) + 1))
ax.barh(lab[::-1], g["f1"][::-1], xerr=g["f1_sd"][::-1].fillna(0), capsize=3,
        color=["#2f6fde" if "ESP32" in t else "#9aa5b1" for t in g["test"][::-1]])
ax.set_xlabel("macro-F1 (%)"); ax.set_xlim(max(0, g["f1"].min() - 10), 100)
ax.set_title("E4: what matters for CSI fall detection (blue = tested on ESP32)")
plt.savefig(os.path.join(WORK_DIR, "fig_E4_ablation.png"), dpi=200, bbox_inches="tight"); plt.show()
"""),
("md", r"""
## What to record for the paper
- [ ] A vs. B: does halving the sampling rate cost accuracy? If not, it justifies the 50 Hz edge model.
- [ ] B vs. C: the value of 4 antenna links over 1.
- [ ] D: the cross-device drop when a model trained on HP hardware is used on a cheap ESP32. E: what ESP32-only training recovers.
"""),
])
