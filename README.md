# WiFi CSI Fall Detection — AIoT project

Paper: *How Far Does WiFi Fall Detection Transfer? Recording Leakage and Room Shift in a Lightweight Edge-AI Pipeline*.

Dataset: [CSI-Bench](https://www.kaggle.com/datasets/guozhenjennzhu/csi-bench), FallDetection subset (Zhu et al., NeurIPS 2025). No hardware is needed.

## Deliverables

| File | What it is |
| --- | --- |
| `WiFi_Fall_Paper_IEEE.docx`, `.pdf` | The IEEE paper. Author names, department and university are placeholders |
| `WiFi_Fall_Seminar.pptx` | The 17-slide seminar deck, with speaker notes and editable charts |
| `results/`, `figures/` | Every result table and figure used in the paper |
| `paper_src/` | Scripts that rebuild the notebooks, paper and deck from the results |

## Main results (compact CNN, three seeds)

| What is held out | Macro-F1 | Within-room balanced accuracy |
| --- | --- | --- |
| Official random split (E1) | 95.2% | not measured |
| Random clips (control, C1) | 93.8% | 80.8% |
| Whole recordings (C2) | 69.8% | 49.3% |
| Whole people (C3) | 69.0% | 57.5% |
| Whole rooms (E2) | 44.7% | 52.8% |
| Whole rooms, per-subcarrier normalization (C6, exploratory) | 57.9% | 59.7% |

A rule that knows only the room scores 81.8% accuracy and exactly 50% within-room balanced accuracy. INT8 gives 79.2 kB and 0.11 ms per window with no accuracy loss.

## Run order

| Step | File | What it produces | Paper |
| --- | --- | --- | --- |
| 1 | `wifi_fall_E1.ipynb` | Cached preprocessed data, 4 models on the official split | Table III (left) |
| 2 | `wifi_fall_E2.ipynb` | Leave-one-room-out for 4 models, per-room CNNs, room-shortcut check | Table III (right), Fig. 3 |
| 3 | `wifi_fall_E2b.ipynb` | Controls C1–C6, recording check, within-room metric | Table IV, Fig. 4 |
| 4 | `wifi_fall_E3.ipynb` | TFLite FP32 vs. INT8, demo files for act 2 | Table V |
| 5 | `wifi_fall_E4.ipynb` | Ablations: 100 vs. 50 Hz, 4 vs. 1 link, HP → ESP32 | Table VI |
| 6 | `make_demo_official.py` | Clips for act 1 of the demo | Seminar slide 10 |

All notebooks were executed on the real data on an Apple M4 laptop with CPU only, and they hold their outputs. To rerun locally, set `CSI_BENCH_ROOT` to the dataset folder and `WORK_DIR` to a shared output folder. The full run takes about 3 hours once the data is downloaded. Set `FAST_MODE=1` for a quick smoke test.

On Kaggle, import a notebook, add the CSI-Bench dataset with **Add Input**, and choose **Run All**. From E2 onward, also add the earlier notebooks' outputs. Only the local run has been tested on the real data.

## Seminar demo (laptop)

```bash
pip install numpy matplotlib paho-mqtt ai-edge-litert
```

Rehearse without a network:

```bash
python demo_fall_alert.py --act 1 --dry-run
```

Act 1 uses official test clips, from rooms and recordings seen in training:

```bash
python demo_fall_alert.py --act 1
```

Act 2 uses room E23, which the model never saw:

```bash
python demo_fall_alert.py --act 2
```

On the phone, open an MQTT client app, connect to `broker.hivemq.com:1883`, and subscribe to the topic the script prints. Add `--topic aiot-demo/<number>/fall` to both acts so the topic stays the same. Clips were chosen at random. Expected results are 20/20 clips with 10/10 falls caught in act 1, and 9/20 clips with 1/10 falls caught in act 2. Record a backup video in case the venue network fails.

## What was and was not verified

- Verified: all notebooks ran on the full 6,700 clips with no errors, the deck passes the PowerPoint file validator, and an independent MQTT subscriber received all 10 act 1 alerts through the public broker.
- Not verified: delivery to a phone app, and a similarity score, which needs Turnitin or your institution's tool. The paper's page count of 5 comes from LibreOffice, so check it in Word.
- Recordings are inferred from session IDs, not documented by the dataset.
- Latency is single-threaded on a laptop CPU, as a stand-in for a gateway.
- The `work/` folder (2.2 GB) holds the caches and models. It can be deleted, but the notebooks then recompute them.
