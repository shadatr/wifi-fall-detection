"""Builds demo_clips_official.npz for act 1 of the seminar demo: 20 random clips (10 falls) from the
official CSI-Bench test split. Their rooms and recordings also appear in the training data.
Usage: python make_demo_official.py <work_dir> <csi_bench_root>"""
import json, os, sys
import numpy as np, pandas as pd

work, root = sys.argv[1], sys.argv[2]
meta = pd.read_csv(os.path.join(work, "fall_meta_50hz.csv"))
X = np.load(os.path.join(work, "fall_X_50hz.npy"), mmap_mode="r")
ids = set(map(str, json.load(open(os.path.join(root, "FallDetection", "splits", "test_id.json")))))
test = meta["id"].astype(str).isin(ids).to_numpy() & (meta["n_feat"].to_numpy() == 232)
y = meta["y"].to_numpy()
rng = np.random.default_rng(0)
pick = rng.permutation(np.concatenate([rng.permutation(np.flatnonzero(test & (y == c)))[:10] for c in (0, 1)]))
np.savez_compressed(os.path.join(work, "demo_clips_official.npz"), X=np.asarray(X[pick], dtype=np.float16), y=y[pick],
                    act=np.array(meta.loc[pick, "act"].astype(str).tolist(), dtype="U32"),
                    env=np.array("official test split"), hz=np.array(50), seen=np.array(True))
print("wrote demo_clips_official.npz:", len(pick), "clips,", int(y[pick].sum()), "falls")
