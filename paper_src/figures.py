"""Paper and slide figures, drawn at IEEE column width from the experiment outputs.
Usage: python figures.py <work_dir> <out_dir>"""
import os, sys, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

WORK, OUT = sys.argv[1], sys.argv[2]
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                     "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 7,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                     "axes.spines.right": False, "savefig.dpi": 300})
BLUE, GREY, DARK, RED = "#2f6fde", "#a9b2bc", "#4d5964", "#d62728"
NAMES = {"rf": "RF", "cnn": "Compact CNN", "cnn_lstm": "CNN-LSTM", "transformer": "Transformer"}
ORDER = ["rf", "cnn", "cnn_lstm", "transformer"]
W = 3.45


def save(fig, name):
    fig.savefig(os.path.join(OUT, name), bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print("fig", name)


def arch():
    fig, ax = plt.subplots(figsize=(W, 1.85))
    ax.set_xlim(-1, 101.5); ax.set_ylim(0, 54); ax.axis("off")
    bw, xs = 21.5, [0.5, 26.6, 52.7, 78.5]
    boxes = [("Sensor node", "AP or ESP32\nCSI, 100 Hz", False),
             ("Edge gateway", "filter, 50 Hz\nINT8 CNN", True),
             ("MQTT broker", "fall event\n(JSON)", False),
             ("Caregiver", "phone\nalert", False)]
    for x, (name, sub, hi) in zip(xs, boxes):
        ax.add_patch(FancyBboxPatch((x, 24), bw, 21, boxstyle="round,pad=0.2,rounding_size=1.5",
                                    fc="#e8f0fc" if hi else "white", ec=BLUE if hi else DARK, lw=1.2 if hi else 0.8))
        ax.text(x + bw / 2, 39.5, name, ha="center", va="center", fontsize=6.2, weight="bold")
        ax.text(x + bw / 2, 30.5, sub, ha="center", va="center", fontsize=5.6, color="#333", linespacing=1.3)
    for i in range(3):
        x0, x1 = xs[i] + bw + 0.6, xs[i + 1] - 0.6
        ax.annotate("", xy=(x1, 34.5), xytext=(x0, 34.5), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=DARK))
    ax.add_patch(FancyBboxPatch((6, 2), 54, 12, boxstyle="round,pad=0.2,rounding_size=1.5",
                                fc="#f2f2f2", ec=DARK, lw=0.8))
    ax.text(33, 10, "Offline training on labelled CSI", ha="center", fontsize=6.2, weight="bold")
    ax.text(33, 5, "train, quantize to INT8, deploy", ha="center", fontsize=5.6, color="#333")
    ax.annotate("", xy=(37.35, 23.6), xytext=(37.35, 14.4), arrowprops=dict(arrowstyle="-|>", lw=0.8, color=DARK))
    ax.plot([0, 50.6, 50.6], [50, 50, 18], ls=(0, (3, 2)), lw=0.7, color=GREY)
    ax.text(1, 51.2, "inside the home: raw CSI never leaves", fontsize=5.6, color="#555", va="bottom")
    save(fig, "fig_arch.png")


def csi_examples(R):
    X = np.load(os.path.join(WORK, "fall_X_50hz.npy"), mmap_mode="r")
    meta = pd.read_csv(os.path.join(WORK, "fall_meta_50hz.csv"))
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.45), sharey=True)
    for ax, cls, name in zip(axes, [1, 0], ["Fall", "Non-fall"]):
        cand = meta.index[(meta.y == cls) & (meta.env == "E24") & (meta.n_feat == 232)]
        i = int(cand[len(cand) // 2])
        im = ax.imshow(np.asarray(X[i, :, :232], np.float32).T, aspect="auto", origin="lower",
                       extent=[0, 5, 0, 232], cmap="viridis", vmin=-2.5, vmax=2.5)
        ax.set_title(f"{name} (room E24)", pad=2)
        ax.set_xlabel("time (s)")
    axes[0].set_ylabel("link × subcarrier")
    cb = fig.colorbar(im, ax=axes, fraction=0.04, pad=0.02)
    cb.ax.tick_params(labelsize=6)
    save(fig, "fig_csi.png")


def per_room(R):
    pr = pd.read_csv(os.path.join(WORK, "results_E2_per_room.csv"))
    envs = sorted(pr.env.unique())
    n = pr.groupby("env")["n_test"].first()
    fig, ax = plt.subplots(figsize=(W, 1.8))
    w = 0.2
    cols = {"rf": GREY, "cnn": BLUE, "cnn_lstm": "#7d8a96", "transformer": DARK}
    for k, m in enumerate(ORDER):
        v = pr[pr.model == m].set_index("env").reindex(envs)["acc"]
        ax.bar(np.arange(len(envs)) + (k - 1.5) * w, v, w, color=cols[m], label=NAMES[m])
    ax.axhline(R["E1"]["cnn"]["acc"], color=BLUE, ls="--", lw=0.8, label="CNN, random split")
    ax.set_xticks(np.arange(len(envs)), [f"{e}\n(n={int(n[e])})" for e in envs])
    ax.set_ylabel("accuracy (%)"); ax.set_ylim(0, 105)
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, columnspacing=0.8,
              handlelength=1.2)
    save(fig, "fig_rooms.png")


def gap(R):
    fig, ax = plt.subplots(figsize=(W, 1.6))
    x = np.arange(len(ORDER))
    a = [R["E1"][m]["f1"] for m in ORDER]
    b = [R["E2"][m]["f1"] for m in ORDER]
    ax.bar(x - 0.18, a, 0.36, color=GREY, label="random split (E1)")
    ax.bar(x + 0.18, b, 0.36, color=BLUE, label="unseen rooms (E2)")
    for i in range(len(ORDER)):
        ax.text(x[i] - 0.18, a[i] + 1, f"{a[i]:.1f}", ha="center", fontsize=6)
        ax.text(x[i] + 0.18, b[i] + 1, f"{b[i]:.1f}", ha="center", fontsize=6)
    ax.axhline(R["shortcut"]["room_only_f1_test"], color=RED, ls=":", lw=0.9,
               label="room-only rule (no CSI), test F1")
    ax.set_xticks(x, [NAMES[m] for m in ORDER]); ax.set_ylabel("macro-F1 (%)"); ax.set_ylim(0, 108)
    ax.legend(ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False, handlelength=1.2)
    save(fig, "fig_gap.png")


def ladder(R):
    conds = [("C1", "random\nclips"), ("C2", "whole\nrecordings"), ("C3", "whole\npeople"), ("E2 unseen rooms", "whole\nrooms")]
    fig, axes = plt.subplots(1, 2, figsize=(W, 1.7), sharey=True)
    x = np.arange(len(conds))
    for ax, get, title in [(axes[0], lambda c, m: R["E2b"][f"{c}|{m}"]["f1"], "Pooled macro-F1 (%)"),
                           (axes[1], lambda c, m: R["within"][f"{c}|{m}"]["bal"], "Within-room balanced acc. (%)")]:
        for off, m, col, lab in [(-0.19, "cnn", BLUE, "Compact CNN"), (0.19, "rf", GREY, "Random forest")]:
            v = [get(c, m) for c, _ in conds]
            ax.bar(x + off, v, 0.36, color=col, label=lab)
            for xi, vi in zip(x + off, v):
                ax.text(xi, vi + 1.5, f"{vi:.0f}", ha="center", fontsize=5.5)
        ax.axhline(50, color=RED, ls=":", lw=0.9, label="chance")
        ax.set_title(title, pad=2); ax.set_xticks(x, [n for _, n in conds], fontsize=5.5); ax.set_ylim(0, 108)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.1), frameon=False, handlelength=1.2)
    fig.tight_layout(pad=0.3)
    save(fig, "fig_ladder.png")


def ablation(R):
    t = pd.read_csv(os.path.join(WORK, "results_E4_raw.csv"))
    g = t.groupby(["config", "setting", "test"])["f1"].agg(["mean", "std"]).reset_index()
    lab = g["config"] + ": " + g["setting"] + " → " + g["test"]
    fig, ax = plt.subplots(figsize=(W, 0.32 * len(g) + 0.4))
    ax.barh(lab[::-1], g["mean"][::-1], xerr=g["std"][::-1].fillna(0), capsize=2,
            color=[BLUE if "ESP32" in s else GREY for s in g["test"][::-1]], error_kw=dict(lw=0.7))
    for yv, v in enumerate(g["mean"][::-1]):
        ax.text(v + 1.5, yv, f"{v:.1f}", va="center", fontsize=6)
    ax.set_xlabel("macro-F1 (%)"); ax.set_xlim(0, 108)
    save(fig, "fig_ablation.png")


if __name__ == "__main__":
    arch()
    rp = os.path.join(OUT, "results.json")
    if os.path.exists(rp):
        R = json.load(open(rp))
        for f in (csi_examples, per_room, gap, ladder, ablation):
            try:
                f(R)
            except Exception as e:
                print("skip", f.__name__, e)
