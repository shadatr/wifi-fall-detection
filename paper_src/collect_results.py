"""Collects all experiment CSVs from a work dir into results.json for the paper and slides.
Usage: python collect_results.py <work_dir> <out_json>"""
import json, os, sys, platform
import pandas as pd

W, OUT = sys.argv[1], sys.argv[2]
rd = lambda f: pd.read_csv(os.path.join(W, f))
R = {}

e1 = rd("results_E1_raw.csv")
R["E1"] = {}
for m, g in e1[e1.split == "test"].groupby("model"):
    R["E1"][m] = dict(acc=g.acc.mean(), acc_sd=g.acc.std(ddof=1) if len(g) > 1 else 0.0,
                      f1=g.f1.mean(), f1_sd=g.f1.std(ddof=1) if len(g) > 1 else 0.0,
                      sens=g.sensitivity.mean(), fa=g.false_alarm.mean(),
                      params=None if pd.isna(g.params.iloc[0]) else int(g.params.iloc[0]),
                      train_s=g.train_s.mean(), n_seeds=len(g))
R["E1_tiers"] = {f"{m}|{s}": dict(f1=g.f1.mean(), acc=g.acc.mean(), sens=g.sensitivity.mean(), fa=g.false_alarm.mean())
                 for (m, s), g in e1.groupby(["model", "split"])}

pooled = rd("results_E2_pooled.csv")
R["E2"] = {m: dict(acc=g.acc.mean(), f1=g.f1.mean(), f1_sd=g.f1.std(ddof=1) if len(g) > 1 else 0.0,
                   sens=g.sensitivity.mean(), fa=g.false_alarm.mean(), n_seeds=len(g))
           for m, g in pooled.groupby("model")}
pr = rd("results_E2_per_room.csv")
R["E2_rooms"] = {f"{r.model}|{r.env}": dict(acc=r.acc, sens=r.sensitivity, fa=r.false_alarm, n=int(r.n_test),
                                            n_fall=int(r.n_fall)) for r in pr.itertuples()}
sc = rd("shortcut_check.csv").iloc[0]
R["shortcut"] = {k: float(sc[k]) for k in sc.index}

e3 = rd("results_E3_raw.csv")
t = e3[e3.split == "test"]
R["E3"] = {}
for v, g in t.groupby("version"):
    R["E3"][v] = dict(size_kB=g.size_kB.mean(), lat_ms=g.latency_ms.median(), f1=g.f1.mean(),
                      f1_sd=g.f1.std(ddof=1) if len(g) > 1 else 0.0, sens=g.sensitivity.mean(),
                      fa=g.false_alarm.mean(), acc=g.acc.mean())
if os.path.exists(os.path.join(W, "table2_edge.csv")):
    t2 = rd("table2_edge.csv")
    if "F1, unseen rooms (%)" in t2.columns:
        for v, val in zip(["FP32", "INT8"], t2["F1, unseen rooms (%)"]):
            R["E3"][v]["f1_unseen"] = float(val)
R["E3_meta"] = dict(cpu=f"{platform.processor() or platform.machine()} ({os.cpu_count()} cores)")

e4 = rd("results_E4_raw.csv")
R["E4"] = [dict(config=c, setting=s, test=tt, f1=g.f1.mean(), f1_sd=g.f1.std(ddof=1) if len(g) > 1 else 0.0,
                sens=g.sensitivity.mean(), fa=g.false_alarm.mean(), acc=g.acc.mean(),
                params=int(g.params.iloc[0]), input=g.input_shape.iloc[0], n_test=int(g.n_test.iloc[0]))
           for (c, s, tt), g in e4.groupby(["config", "setting", "test"])]

t = rd("table_E2b.csv")
R["E2b"] = {f"{r.condition}|{r.model}": dict(f1=r.f1, f1_sd=r.f1_sd, sens=r.sens, fa=r.fa) for r in t.itertuples()}
w = rd("table_within_room.csv")
R["within"] = {f"{r.condition}|{r.model}": dict(bal=r[3], sd=r[4]) for r in w.itertuples()}
wr = rd("within_room_raw.csv").groupby(["condition", "model", "stratum"]).bal.mean()
R["within_rooms"] = {"|".join(k): float(v) for k, v in wr.items()}
R["recordings"] = {k: float(v) for k, v in rd("recording_check.csv").iloc[0].items()}

json.dump(R, open(OUT, "w"), indent=1, default=float)
print("wrote", OUT)
print(json.dumps({k: R[k] for k in ["E1", "E2", "shortcut", "E3"]}, indent=1, default=float)[:3000])
