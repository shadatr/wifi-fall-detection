"""Builds wifi_fall_E2b.ipynb (controls that explain the E1-to-E2 gap), reusing the data cells of wifi_fall_E2.ipynb."""
import sys, os
import nbformat as nbf
OUT_DIR = sys.argv[1]
e2 = nbf.read(os.path.join(OUT_DIR, "wifi_fall_E2.ipynb"), as_version=4)
code = lambda s: nbf.v4.new_code_cell(s.strip())
md = lambda s: nbf.v4.new_markdown_cell(s.strip())

cells = [md(r"""
# WiFi CSI Fall Detection — Experiment E2b (why does accuracy collapse?)

E1 gives about 95% macro-F1 and E2 gives about 45%. This notebook finds out why, using only the compact CNN and the random forest.

| Condition | What is held out | Question |
|---|---|---|
| **C1** | random 1/6 of clips, same code path as E2 | positive control: is the E2 code broken? |
| **C2** | whole recordings (5 folds) | how much of E1 comes from clips of one recording on both sides of the split? |
| **C3** | whole people (5 folds) | does the model transfer to a new person, rooms allowed to overlap? |
| **C4** | whole rooms, CNN trained with room-and-class-balanced weights | does removing the room–label link recover anything? |
| **C5** | whole recordings, CNN with per-subcarrier normalization | does removing the static channel fingerprint from the input help? |
| **C6** | whole rooms, CNN with per-subcarrier normalization | the same question for unseen rooms |

Recordings are inferred: CSI-Bench session IDs step by 1000 inside a continuous capture, so a different step starts a new recording. Run E1 and E2 first. Finished conditions are cached in `results_E2b_<condition>.csv`, and `E2B_ONLY=C1,C2` limits a run to some conditions.
""")]
cells += [code(e2.cells[i].source) for i in [1, 2, 3, 4]]
cells += [md("## Data (same pipeline as E1)")]
cells += [code(e2.cells[i].source) for i in [6, 7, 8, 9, 10, 11]]

cells += [md("## Recordings\n\nA new recording starts wherever the session ID does not step by 1000 within the same user, activity, room and device."), code(r"""
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, train_test_split
env_arr = meta["env"].astype(str).to_numpy()
user_arr = meta["user"].astype(str).to_numpy()
key = ["user", "act", "env", "device"]
sess = meta["file_path"].astype(str).str.extract(r"session_(\d+)")[0].astype(int)
tmp = meta.assign(_s=sess).sort_values(key + ["_s"])
new_rec = (tmp.groupby(key)["_s"].diff() != 1000)
rec_arr = pd.Series(new_rec.cumsum().to_numpy(), index=tmp.index).reindex(meta.index).to_numpy()
print("clips", len(meta), "| recordings", len(np.unique(rec_arr)), "| median clips per recording",
      int(np.median(np.bincount(rec_arr)[1:])))

# Does the official split put one recording on both sides?
tr_rec = set(rec_arr[load_split("train_id")])
leak = np.mean([r in tr_rec for r in rec_arr[load_split("test_id")]]) * 100
print(f"official test clips whose recording also has training clips: {leak:.1f}%")

# Signal check: are neighbouring clips more alike than other clips of the same person, activity and room?
Xm = np.load(os.path.join(WORK_DIR, "fall_X_50hz.npy"), mmap_mode="r") if not FAST_MODE else X
fp = lambda i: np.asarray(Xm[i, :, :232], np.float32).std(0)
rng = np.random.default_rng(0)
order = tmp.index.to_numpy(); same = (new_rec.to_numpy() == False)
adj_pairs = [(order[k - 1], order[k]) for k in np.flatnonzero(same)]
adj_pairs = [adj_pairs[k] for k in rng.permutation(len(adj_pairs))[:400]]
hp = np.flatnonzero(meta["n_feat"].to_numpy() == 232)
groups = pd.DataFrame({"i": hp, "g": meta.iloc[hp][["user", "act", "env"]].astype(str).agg("|".join, axis=1).to_numpy(), "r": rec_arr[hp]})
far_pairs = []
for _, d in groups.groupby("g"):
    if d.r.nunique() > 1:
        for _ in range(40):
            a, b = rng.choice(d.index, 2, replace=False)
            if d.r[a] != d.r[b]:
                far_pairs.append((d.i[a], d.i[b]))
corr = lambda pairs: float(np.mean([np.corrcoef(fp(a), fp(b))[0, 1] for a, b in pairs])) if pairs else float("nan")
c_adj, c_far = corr(adj_pairs), corr(far_pairs)
print(f"fingerprint correlation: neighbouring clips {c_adj:.3f} | same person, activity, room, other recording {c_far:.3f} ({len(far_pairs)} pairs)")
pd.DataFrame([dict(n_recordings=len(np.unique(rec_arr)), leak_pct=leak, corr_adjacent=c_adj, corr_other_recording=c_far)]).to_csv(
    os.path.join(WORK_DIR, "recording_check.csv"), index=False)
""")]

cells += [md("## Controls"), code(r"""
ONLY = os.environ.get("E2B_ONLY", "C1,C2,C3,C4,C5,C6").split(",")
E2B_SEEDS = SEEDS
F_all = feats_for(np.arange(len(y)))

def fit_weighted(Xtr, ytr, wtr, Xva, yva, wva, seed):
    keras.utils.set_random_seed(seed)
    model = BUILDERS["cnn"](Xtr.shape[1:])
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    cbs = [keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True,
                                         start_from_epoch=0 if FAST_MODE else 10),
           keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=3)]
    model.fit(Xtr, ytr, sample_weight=wtr, validation_data=(Xva, yva, wva), epochs=EPOCHS, batch_size=BATCH,
              callbacks=cbs, verbose=0)
    return model

def per_subcarrier(Xs):
    # z-score each subcarrier over time within a clip, which removes its static level. Padded zeros stay zero.
    return (Xs - Xs.mean(1, keepdims=True)) / (Xs.std(1, keepdims=True) + 1e-6)

def room_class_weights(idx):
    # Every room-class pair gets the same total weight, so the room says nothing about the label.
    keys = pd.Series(env_arr[idx]) + "|" + pd.Series(y[idx]).astype(str)
    w = 1.0 / keys.map(keys.value_counts()).to_numpy()
    return (w / w.mean()).astype(np.float32)

def group_val(rest, groups, seed=0):
    gss = GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed)
    a, b = next(gss.split(rest, groups=groups[rest]))
    return rest[a], rest[b]

def folds_for(cond):
    all_idx = np.arange(len(y))
    if cond == "C1":
        tr, te = train_test_split(all_idx, test_size=1 / 6, stratify=y, random_state=0)
        a, b = train_test_split(tr, test_size=0.15, stratify=y[tr], random_state=0)
        return [("random", a, b, te)]
    if cond in ("C2", "C3", "C5"):
        groups = user_arr if cond == "C3" else rec_arr
        out = []
        for k, (rest, te) in enumerate(GroupKFold(n_splits=5).split(all_idx, groups=groups)):
            a, b = group_val(rest, rec_arr)
            out.append((f"fold{k}", a, b, te))
        return out
    if cond in ("C4", "C6"):
        out = []
        for env in sorted(set(env_arr)):
            rest, te = np.flatnonzero(env_arr != env), np.flatnonzero(env_arr == env)
            a, b = train_test_split(rest, test_size=0.15, stratify=y[rest], random_state=0)
            out.append((env, a, b, te))
        return out

all_rows = []
for cond in ["C1", "C2", "C3", "C4", "C5", "C6"]:
    path = os.path.join(WORK_DIR, f"results_E2b_{cond}.csv")
    if os.path.exists(path):
        all_rows.append(pd.read_csv(path)); print(cond, "loaded from cache"); continue
    if cond not in ONLY:
        continue
    pred = []
    for fold, tr, va, te in folds_for(cond):
        print(cond, fold, "train", len(tr), "val", len(va), "test", len(te), flush=True)
        if cond in ("C1", "C2", "C3"):
            for seed in E2B_SEEDS:
                rf = RandomForestClassifier(n_estimators=100 if FAST_MODE else 400, class_weight="balanced",
                                            n_jobs=-1, random_state=seed).fit(F_all[tr], y[tr])
                pred.append(pd.DataFrame(dict(model="rf", seed=seed, fold=fold, idx=te, y=y[te], p=rf.predict(F_all[te]))))
        Xtr, Xva, Xte = as_float(tr), as_float(va), as_float(te)
        if cond in ("C5", "C6"):
            Xtr, Xva, Xte = per_subcarrier(Xtr), per_subcarrier(Xva), per_subcarrier(Xte)
        for seed in E2B_SEEDS:
            if cond == "C4":
                m = fit_weighted(Xtr, y[tr], room_class_weights(tr), Xva, y[va], room_class_weights(va), seed)
            else:
                m, _ = fit_nn("cnn", Xtr, y[tr], Xva, y[va], seed)
            pred.append(pd.DataFrame(dict(model="cnn", seed=seed, fold=fold, idx=te, y=y[te], p=predict(m, Xte))))
            keras.backend.clear_session()
    pred = pd.concat(pred)
    pred.to_csv(os.path.join(WORK_DIR, f"predictions_E2b_{cond}.csv"), index=False)
    rows = []
    for (mod, seed), d in pred.groupby(["model", "seed"]):
        s = score(d["y"].to_numpy(), d["p"].to_numpy())
        rows.append(dict(condition=cond, model=mod, seed=seed, **s, balanced_acc=(s["sensitivity"] + 100 - s["false_alarm"]) / 2))
    df = pd.DataFrame(rows); df.to_csv(path, index=False); all_rows.append(df)
    print(df.groupby("model")[["f1", "sensitivity", "false_alarm", "balanced_acc"]].mean().round(1), flush=True)
"""),
md("## Summary\n\nE1 and E2 are added for comparison. Balanced accuracy of 50% means no better than chance."), code(r"""
e1 = pd.read_csv(os.path.join(WORK_DIR, "results_E1_raw.csv")); e1 = e1[(e1.split == "test") & e1.model.isin(["cnn", "rf"])].assign(condition="E1 official split")
e2 = pd.read_csv(os.path.join(WORK_DIR, "results_E2_pooled.csv")); e2 = e2[e2.model.isin(["cnn", "rf"])].assign(condition="E2 unseen rooms")
ref = pd.concat([e1, e2]); ref["balanced_acc"] = (ref.sensitivity + 100 - ref.false_alarm) / 2
full = pd.concat([ref[["condition", "model", "seed", "f1", "sensitivity", "false_alarm", "balanced_acc"]]] + all_rows, ignore_index=True)
s = full.groupby(["condition", "model"]).agg(f1=("f1", "mean"), f1_sd=("f1", "std"), sens=("sensitivity", "mean"),
                                             fa=("false_alarm", "mean"), bal=("balanced_acc", "mean"), bal_sd=("balanced_acc", "std")).reset_index()
s.round(2).to_csv(os.path.join(WORK_DIR, "table_E2b.csv"), index=False)
s.round(1)
"""),
md("""## Within-room balanced accuracy

Pooled scores can still reward knowing the room. Here each room-device group with at least 10 clips of each class is scored on its own, and the groups are averaged. A rule that knows only the room scores exactly 50% on this metric, so anything above 50% is real fall discrimination."""), code(r"""
strata = meta["env"].astype(str) + "|" + meta["device"].astype(str)
counts = pd.crosstab(strata, y)
keep = counts[(counts[0] >= 10) & (counts[1] >= 10)].index.tolist()
print("groups scored:", keep)

def within(pred):
    pred = pred.assign(stratum=strata.to_numpy()[pred["idx"].to_numpy()])
    rows = []
    for (mod, seed, st), d in pred[pred.stratum.isin(keep)].groupby(["model", "seed", "stratum"]):
        if d.y.nunique() == 2:
            s_ = score(d.y.to_numpy(), d.p.to_numpy())
            rows.append(dict(model=mod, seed=seed, stratum=st, bal=(s_["sensitivity"] + 100 - s_["false_alarm"]) / 2))
    return pd.DataFrame(rows)

w_rows = []
for cond, f in [("C1", "predictions_E2b_C1.csv"), ("C2", "predictions_E2b_C2.csv"), ("C3", "predictions_E2b_C3.csv"),
                ("E2 unseen rooms", "predictions_E2.csv"), ("C4", "predictions_E2b_C4.csv"),
                ("C5", "predictions_E2b_C5.csv"), ("C6", "predictions_E2b_C6.csv")]:
    w_rows.append(within(pd.read_csv(os.path.join(WORK_DIR, f))).assign(condition=cond))
wr = pd.concat(w_rows)
wr.round(2).to_csv(os.path.join(WORK_DIR, "within_room_raw.csv"), index=False)
per_seed = wr.groupby(["condition", "model", "seed"]).bal.mean().reset_index()
w = per_seed.groupby(["condition", "model"]).bal.agg(["mean", "std"]).round(2).reset_index()
w.to_csv(os.path.join(WORK_DIR, "table_within_room.csv"), index=False)
print(wr.groupby(["condition", "model", "stratum"]).bal.mean().unstack().round(1))
w
""")]
nb = nbf.v4.new_notebook(cells=cells, metadata=e2.metadata)
path = os.path.join(OUT_DIR, "wifi_fall_E2b.ipynb"); nbf.write(nb, path); print("wrote", path, len(cells))
