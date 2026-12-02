"""Seminar demo: replay WiFi CSI clips through the INT8 edge model and send an MQTT alert to a
phone when a fall is detected. It has two acts:
    act 1: official test split, rooms and recordings the model trained on (expected to look good)
    act 2: a room the model never saw (expected to miss most falls, which is the paper's finding)

Files: act 1 uses cnn_int8.tflite + demo_clips_official.npz, act 2 uses demo_model_int8.tflite + demo_clips.npz

Setup (laptop):
    pip install numpy matplotlib paho-mqtt ai-edge-litert   # or: tensorflow
Phone: install any MQTT client app (e.g. "IoT MQTT Panel" or "MyMQTT"), connect to
broker.hivemq.com port 1883, and subscribe to the topic this script prints.

Run:
    python demo_fall_alert.py --act 1         # live plot + MQTT alerts, official split
    python demo_fall_alert.py --act 2         # the same, unseen room
    python demo_fall_alert.py --dry-run       # no network: alerts are only printed
    python demo_fall_alert.py --speed 3       # replay 3x faster than real time
"""
import argparse
import json
import random
import time

import numpy as np


def load_interpreter(path):
    try:
        from ai_edge_litert.interpreter import Interpreter
    except ImportError:
        try:
            from tflite_runtime.interpreter import Interpreter
        except ImportError:
            import tensorflow as tf
            Interpreter = tf.lite.Interpreter
    it = Interpreter(model_path=path, num_threads=1)
    it.allocate_tensors()
    return it


class EdgeModel:
    def __init__(self, path):
        self.it = load_interpreter(path)
        self.inp = self.it.get_input_details()[0]
        self.out = self.it.get_output_details()[0]

    def fall_probability(self, clip):
        x = clip[None].astype(np.float32)
        if self.inp["dtype"] == np.int8:
            s, z = self.inp["quantization"]
            x = np.clip(np.round(x / s + z), -128, 127).astype(np.int8)
        self.it.set_tensor(self.inp["index"], x)
        self.it.invoke()
        out = self.it.get_tensor(self.out["index"])[0].astype(np.float32)
        if self.out["dtype"] == np.int8:
            s, z = self.out["quantization"]
            out = (out - z) * s
        return float(out[1] / max(out.sum(), 1e-6))


def make_publisher(args):
    if args.dry_run:
        return lambda msg: print("   [dry-run] would publish:", msg)
    import paho.mqtt.publish as publish
    return lambda msg: publish.single(args.topic, msg, hostname=args.broker, port=args.port, qos=1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--act", type=int, choices=[1, 2], default=2)
    ap.add_argument("--model", default=None, help="overrides the model of the chosen act")
    ap.add_argument("--clips", default=None, help="overrides the clips of the chosen act")
    ap.add_argument("--broker", default="broker.hivemq.com")
    ap.add_argument("--port", type=int, default=1883)
    ap.add_argument("--topic", default=f"aiot-demo/{random.randint(1000, 9999)}/fall")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--speed", type=float, default=1.0, help="replay speed (1 = real time, 5 s per clip)")
    ap.add_argument("--dry-run", action="store_true", help="print alerts instead of sending them")
    ap.add_argument("--no-plot", action="store_true")
    args = ap.parse_args()
    args.model = args.model or ("cnn_int8.tflite" if args.act == 1 else "demo_model_int8.tflite")
    args.clips = args.clips or ("demo_clips_official.npz" if args.act == 1 else "demo_clips.npz")

    data = np.load(args.clips, allow_pickle=False)
    X, y, acts, room, hz = data["X"], data["y"], data["act"], str(data["env"]), int(data["hz"])
    model = EdgeModel(args.model)
    publish = make_publisher(args)
    seen = "seen" in data.files
    where = room if seen else f"unseen room {room}"
    print(f"{'Same rooms and recordings as training' if seen else f'Room {room} was NEVER seen in training'}. "
          f"{len(X)} clips, {int(y.sum())} real falls.")
    if not args.dry_run:
        print(f"Phone: subscribe to  {args.topic}  on {args.broker}:{args.port}")

    plt = None
    if not args.no_plot:
        import matplotlib.pyplot as plt
        plt.ion()
        fig, ax = plt.subplots(figsize=(9, 3.5))

    hits = caught = 0
    for i, (clip, truth, act) in enumerate(zip(X, y, acts)):
        clip = clip.astype(np.float32)
        t0 = time.perf_counter()
        p = model.fall_probability(clip)
        ms = (time.perf_counter() - t0) * 1e3
        fall = p >= args.threshold
        hits += int(fall == bool(truth))
        caught += int(fall and bool(truth))
        verdict = "FALL DETECTED" if fall else "normal"
        print(f"[{i + 1:2d}/{len(X)}] true activity: {act:12s} -> {verdict:13s} "
              f"(p_fall={p:.2f}, {ms:.1f} ms on CPU)")
        if fall:
            publish(json.dumps({"event": "fall", "room": room, "p_fall": round(p, 2),
                                "time": time.strftime("%H:%M:%S")}))

        n = int(np.count_nonzero(np.abs(clip).sum(0)))
        signal = clip[:, :n].mean(1)
        steps = 20
        for k in range(1, steps + 1):
            if plt is not None:
                ax.clear()
                tt = np.arange(len(signal)) / hz
                cut = len(signal) * k // steps
                ax.plot(tt[:cut], signal[:cut], color="#d62728" if fall else "#2f6fde", lw=1.5)
                ax.set_xlim(0, len(signal) / hz)
                ax.set_ylim(signal.min() - 0.5, signal.max() + 0.5)
                ax.set_xlabel("time (s)")
                ax.set_ylabel("mean CSI amplitude")
                ax.set_title(f"{where} | clip {i + 1}: {verdict}  p_fall={p:.2f}",
                             color="#d62728" if fall else "black", fontweight="bold")
                plt.pause(5 / args.speed / steps)
            else:
                time.sleep(5 / args.speed / steps)
    print(f"\n{where}: correct on {hits}/{len(X)} clips, caught {caught}/{int(y.sum())} falls.")
    if plt is not None:
        plt.ioff()
        plt.show()


if __name__ == "__main__":
    main()
