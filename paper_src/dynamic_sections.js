// Result-dependent paper text. Every number is read from results.json, so a re-run updates the paper.
const MODELS = ["rf", "cnn", "cnn_lstm", "transformer"];
const NAME = { rf: "Random forest", cnn: "Compact CNN", cnn_lstm: "CNN-LSTM", transformer: "Transformer" };
const n0 = (v) => Number(v).toFixed(0);
const n1 = (v) => (v == null || Number.isNaN(v) ? "–" : Number(v).toFixed(1));
const n2 = (v) => (v == null || Number.isNaN(v) ? "–" : Number(v).toFixed(2));
const pm = (m, s) => `${n1(m)} ± ${n1(s)}`;
const k = (p) => (p ? (p / 1000).toFixed(1) : "–");

module.exports = (R) => {
  const E1 = R.E1, E2 = R.E2, SC = R.shortcut, E3 = R.E3, E4 = R.E4, B = R.E2b, W = R.within, REC = R.recordings;
  const fp = E3.FP32, q = E3.INT8;
  const f = (c, m) => B[`${c}|${m}`] || {};
  const w = (c, m) => W[`${c}|${m}`] || {};
  const E2N = "E2 unseen rooms";
  const abl = (c, t) => E4.find((r) => r.config === c && (!t || r.test.includes(t)));
  const A = abl("A"), Bb = abl("B"), Cc = abl("C"), Dh = abl("D", "HP"), De = abl("D", "ESP32"), Ee = abl("E");
  // How often the CNN predicts a fall in a held-out room, against the true share of falls there.
  const predRate = (env) => { const r = R.E2_rooms[`cnn|${env}`]; const nf = r.n - r.n_fall; return (r.sens * r.n_fall + r.fa * nf) / r.n; };
  const share = (env) => { const r = R.E2_rooms[`cnn|${env}`]; return 100 * r.n_fall / r.n; };
  const wr = (c, m, s) => n0(R.within_rooms[`${c}|${m}|${s}`]);

  const ladderRow = (label, c, withRf = true) => [label, pm(f(c, "cnn").f1, f(c, "cnn").f1_sd), w(c, "cnn").bal == null ? "–" : pm(w(c, "cnn").bal, w(c, "cnn").sd),
    withRf ? pm(f(c, "rf").f1, f(c, "rf").f1_sd) : "–", withRf && w(c, "rf").bal != null ? pm(w(c, "rf").bal, w(c, "rf").sd) : "–"];

  return {
    title: "How Far Does WiFi Fall Detection Transfer? Recording Leakage and Room Shift in a Lightweight Edge-AI Pipeline",
    authors: [["[Student Name 1]", "Dept. of Computer Engineering", "[University], [City], [Country]", "[email]"],
              ["[Student Name 2]", "Dept. of Computer Engineering", "[University], [City], [Country]", "[email]"]],
    abstract:
      `WiFi channel state information (CSI) promises fall detection without cameras or wearables, using radios already in the home. ` +
      `We built an AIoT pipeline in which a compact convolutional network (${k(E1.cnn.params)}k parameters) runs on an edge gateway and sends only an MQTT alert. ` +
      `On the official random split of the public CSI-Bench fall dataset it reaches ${n1(E1.cnn.f1)}% macro-F1, and full-integer quantization reduces it to ${n1(q.size_kB)} kB and ${n2(q.lat_ms)} ms per window with no loss of accuracy. ` +
      `We then show that this score does not transfer. All official test clips share a continuous recording with the training data. ` +
      `Macro-F1 falls to ${n1(f("C2", "cnn").f1)}% when whole recordings are held out and to ${n1(E2.cnn.f1)}% in unseen rooms, while a positive control through the same code gives ${n1(f("C1", "cnn").f1)}%. ` +
      `A rule that knows only the room reaches ${n1(SC.room_only_acc_all)}% accuracy, so we introduce a within-room metric on which that rule scores 50%. On this metric the CNN scores ${n1(w("C1", "cnn").bal)}% on random clips but ${n1(w("C2", "cnn").bal)}% on held-out recordings. ` +
      `An exploratory change, normalizing each subcarrier over time, raises unseen-room macro-F1 to ${n1(f("C6", "cnn").f1)}%. ` +
      `Edge deployment is therefore feasible, but cross-room evaluation should precede any claim of real-world fall detection.`,
    keywords: "AIoT, WiFi sensing, channel state information, fall detection, edge AI, data leakage, domain generalization",

    tables: {
      main: {
        caption: "All Models on the Official Split (E1) and on Unseen Rooms (E2)",
        header: ["Model", "kP", "E1 F1", "E1 Sens.", "E1 FA", "E2 F1", "E2 Sens.", "E2 FA"],
        widths: [1040, 400, 840, 480, 440, 840, 480, 440],
        rows: MODELS.map((m) => [NAME[m], m === "rf" ? "–" : k(E1[m].params), pm(E1[m].f1, E1[m].f1_sd), n1(E1[m].sens), n1(E1[m].fa),
          pm(E2[m].f1, E2[m].f1_sd), n1(E2[m].sens), n1(E2[m].fa)]),
        highlight: [1],
        note: "kP = thousands of parameters. Values in %, mean ± standard deviation over three seeds. Sens. = fall sensitivity, FA = false-alarm rate. E2 pools six leave-one-environment-out folds.",
      },
      ladder: {
        caption: "What Is Held Out Decides the Score (E2b)",
        header: ["Held out", "CNN F1", "CNN within-room", "RF F1", "RF within-room"],
        widths: [1720, 830, 830, 830, 830],
        rows: [
          ladderRow("C1: random clips", "C1"),
          ladderRow("C2: whole recordings", "C2"),
          ladderRow("C3: whole people", "C3"),
          ladderRow("E2: whole rooms", E2N),
          ladderRow("C4: rooms, balanced weights", "C4", false),
          ladderRow("C5: recordings, per-subcarrier", "C5", false),
          ladderRow("C6: rooms, per-subcarrier", "C6", false),
        ],
        note: "Values in %, mean ± standard deviation over three seeds. Within-room = within-room balanced accuracy, on which a rule that knows only the room scores 50%.",
      },
      edge: {
        caption: "Edge Deployment of the Compact CNN (E3)",
        header: ["Version", "Size (kB)", "Latency (ms)", "F1 E1", "F1 E2", "Sens.", "FA"],
        widths: [720, 660, 780, 960, 660, 620, 620],
        rows: [["FP32", fp], ["INT8", q]].map(([v, r]) => [v, n1(r.size_kB), n2(r.lat_ms), pm(r.f1, r.f1_sd), n1(r.f1_unseen), n1(r.sens), n1(r.fa)]),
        highlight: [1],
        note: "TensorFlow Lite models. Latency is the median single-thread time per 5 s window on an Apple M4 laptop CPU, used as a stand-in for a gateway. Sens. and FA are on the E1 test set.",
      },
      ablation: {
        caption: "Ablations on the Official Split (E4)",
        header: ["Cfg.", "Training setting", "Tested on", "F1", "Sens.", "FA"],
        widths: [420, 1660, 1100, 860, 500, 500],
        rows: E4.map((r) => [r.config, r.setting, r.test, pm(r.f1, r.f1_sd), n1(r.sens), n1(r.fa)]),
        note: "Values in %, compact CNN. These scores carry the leakage described in Section V-B, so only the differences between rows should be read.",
      },
    },

    figures: {
      arch: { file: "fig_arch.png", caption: "AIoT architecture. Inference runs on the edge gateway; only a fall alert leaves the home." },
      csi: { file: "fig_csi.png", caption: "Normalized CSI amplitude of one fall and one non-fall clip from room E24. Horizontal bands stay stable through each clip and differ between the two, while neither shows an obvious fall-specific pattern over time." },
      ladder: { file: "fig_ladder.png", caption: "Scores as the held-out unit grows from clips to rooms. The left panel can still reward recognizing the room; the right panel cannot. The dotted line marks chance." },
      rooms: { file: "fig_rooms.png", caption: "Accuracy per held-out room in E2. The dashed line is the CNN on the official split, and n is the number of clips in the room." },
    },

    results: {
      title: "Experiments and Results",
      paras: [
        { sub: "A. Official Split (E1)" },
        `Table III (left) reports the official CSI-Bench split, and our scores agree with the 92–95% published for it [7]. The compact CNN reaches ${pm(E1.cnn.f1, E1.cnn.f1_sd)}% macro-F1, level with the Transformer (${pm(E1.transformer.f1, E1.transformer.f1_sd)}%) at ${k(E1.cnn.params)}k against ${k(E1.transformer.params)}k parameters. ` +
        `The CNN-LSTM scores ${n1(E1.cnn_lstm.f1)}% and the random forest ${n1(E1.rf.f1)}%. Read alone, this result suggests that a very small model is enough.`,
        { table: "main" },
        { sub: "B. Why the Official Split Is Optimistic" },
        `Two properties of the data give a model a route to a high score that does not involve falls. First, recordings: all ${n0(REC.leak_pct)}% of official test clips come from a recording that also has clips in the training set. ` +
        `Neighbouring clips have a CSI fingerprint correlation of ${n2(REC.corr_adjacent)}, against ${n2(REC.corr_other_recording)} for clips of the same person, activity and room from another recording. Since one recording holds one activity, recognizing the recording gives the label. ` +
        `Second, rooms: predicting each room's majority label with no CSI gives ${n1(SC.room_only_acc_all)}% accuracy overall, and a random forest trained on CSI identifies the room in ${n1(SC.room_from_csi_acc)}% of clips. Fig. 2 shows the static bands that could support such recognition.`,
        { figure: "csi" },
        { sub: "C. Unseen Rooms (E2)" },
        `In leave-one-environment-out testing, every model falls below the 50% expected from guessing (Table III, right): the CNN scores ${n1(E2.cnn.f1)}%, the CNN-LSTM ${n1(E2.cnn_lstm.f1)}%, the Transformer ${n1(E2.transformer.f1)}% and the random forest ${n1(E2.rf.f1)}%. The CNN detects ${n1(E2.cnn.sens)}% of falls and raises false alarms on ${n1(E2.cnn.fa)}% of non-falls. ` +
        `Scores under chance have a simple cause. A model trained without a fall-heavy room has seen fewer falls and predicts them less often, and the reverse holds for a room with few falls. The CNN flags ${n0(predRate("E22"))}% of clips in E22, where ${n0(share("E22"))}% are falls, but ${n0(predRate("E23"))}% in E23, where ${n0(share("E23"))}% are falls. Fig. 3 shows per-room accuracy.`,
        { figure: "rooms" },
        { sub: "D. Isolating the Cause (E2b)" },
        `Table IV and Fig. 4 separate the possible causes. The positive control C1 passes through the E2 code and gives ${n1(f("C1", "cnn").f1)}% for the CNN and ${n1(f("C1", "rf").f1)}% for the forest, so the drop is not an implementation error. ` +
        `Holding out whole recordings (C2) costs the CNN ${n1(f("C1", "cnn").f1 - f("C2", "cnn").f1)} points, and holding out people (C3) gives a similar ${n1(f("C3", "cnn").f1)}%. ` +
        `The ranking also reverses: the forest, which loses to the CNN on the official split, leads with ${n1(f("C2", "rf").f1)}% and ${n1(f("C3", "rf").f1)}%. These forest scores, however, sit close to the ${n1(SC.room_only_acc_all)}% accuracy of the room-only rule.`,
        `Within-room balanced accuracy resolves this. The CNN falls from ${n1(w("C1", "cnn").bal)}% on random clips to ${n1(w("C2", "cnn").bal)}% on held-out recordings, which is chance, and the forest falls from ${n1(w("C1", "rf").bal)}% to ${n1(w("C2", "rf").bal)}%. ` +
        `For new people the two reach ${n1(w("C3", "cnn").bal)}% and ${n1(w("C3", "rf").bal)}%, and for unseen rooms ${n1(w(E2N, "cnn").bal)}% and ${n1(w(E2N, "rf").bal)}%. Much of the high pooled score of the forest therefore appears to be room recognition.`,
        { figure: "ladder" },
        { table: "ladder" },
        `Balancing every room-class pair during training (C4) does not help: unseen-room macro-F1 stays at ${n1(f("C4", "cnn").f1)}% and within-room accuracy at ${n1(w("C4", "cnn").bal)}%. The link between room and label is thus not the only obstacle. ` +
        `Per-subcarrier normalization, which removes the static bands of Fig. 2, does help. It raises the CNN from ${n1(E2.cnn.f1)}% to ${n1(f("C6", "cnn").f1)}% macro-F1 in unseen rooms (within-room ${n1(w(E2N, "cnn").bal)}% to ${n1(w("C6", "cnn").bal)}%, false alarms ${n1(E2.cnn.fa)}% to ${n1(f("C6", "cnn").fa)}%) and from ${n1(f("C2", "cnn").f1)}% to ${n1(f("C5", "cnn").f1)}% on held-out recordings. ` +
        `Some transferable signal therefore exists. We chose this change after inspecting the data, so the gain is exploratory and needs confirmation on independent data.`,
        { sub: "E. Edge Deployment (E3)" },
        `We converted the CNN to TensorFlow Lite in FP32 and with full-integer post-training quantization [9], calibrated on 200 training clips. Table V shows that INT8 reduces the model from ${n1(fp.size_kB)} kB to ${n1(q.size_kB)} kB and latency from ${n2(fp.lat_ms)} ms to ${n2(q.lat_ms)} ms per window, while macro-F1 stays level at ${n1(fp.f1)}% and ${n1(q.f1)}%. ` +
        `On unseen rooms the two versions also agree (${n1(fp.f1_unseen)}% and ${n1(q.f1_unseen)}%): quantization neither causes nor cures the transfer problem. Inference takes a tiny fraction of the 5 s window, which leaves ample margin for much slower gateway hardware.`,
        { table: "edge" },
        `An end-to-end replay of 20 randomly chosen clips (10 falls) through the alert logic shows the practical meaning of these results. With official test clips, the INT8 model was correct on 20 of 20 clips. With clips from unseen room E23, the same pipeline was correct on 9 of 20 and caught 1 of 10 falls.`,
        { sub: "F. Ablations (E4)" },
        `Table VI varies one factor at a time on the official split. Lowering the rate from 100 Hz to 50 Hz leaves macro-F1 unchanged (${n1(A.f1)}% and ${n1(Bb.f1)}%) while halving the input length. One antenna link instead of four costs ${n1(Bb.f1 - Cc.f1)} points (${n1(Cc.f1)}%). ` +
        `A model trained on the HP device reaches ${n1(Dh.f1)}% on HP clips but only ${n1(De.f1)}% on ESP32 clips, where it detects ${n1(De.sens)}% of falls, so it does not transfer to the cheaper receiver. Training on ESP32 clips alone gives ${n1(Ee.f1)}%, measured on only ${Ee.n_test} test clips.`,
        { table: "ablation" },
      ],
    },

    discussion: {
      title: "Discussion",
      paras: [
        `The main lesson concerns evaluation. A score of ${n0(E1.cnn.f1)}% on this split says little about a new home, because the model can reach it by recognizing recordings. We do not claim that the benchmark is flawed for its purpose, since a random split is a legitimate way to compare models under one distribution. ` +
        `The risk lies in reading such a score as a promise of real-world performance. It can also mislead model selection: here the split favoured the CNN over the forest, and removing the leak reversed that order. We recommend that CSI fall-detection studies report grouped splits, a room-only baseline and a within-room metric next to any random-split result.`,
        `For the AIoT design, the results are mixed. The edge side works: the INT8 model is small and fast, and only an alert leaves the home, which keeps raw CSI private. The sensing side does not yet work well enough. In unseen rooms the best configuration we tested still raises false alarms on ${n0(f("C6", "cnn").fa)}% of non-fall clips and misses ${n0(100 - f("C6", "cnn").sens)}% of falls, which would be unusable in a home.`,
        `The study has limitations. Recordings are inferred from session identifiers rather than documented. Each room has few recordings of each class, so grouped results vary strongly between rooms: for C2, the CNN scores ${wr("C2", "cnn", "E24|HP")}% on E24 but ${wr("C2", "cnn", "E25|HP")}% on E25, and scores below 50% most likely reflect the small number of groups. ` +
        `Seeds capture training variation but not the uncertainty from having only six rooms. Whole-person folds can still share rooms, and U11 appears in five of the six. We replayed recorded CSI without a live trial, measured latency on a laptop CPU, and the ESP32 clips come from one room, which confounds device and room effects. ` +
        `We also tried only one transfer remedy besides class balancing. Future work should confirm per-subcarrier normalization on independent data, test room-invariant training and velocity-profile features [6], and run a live ESP32 trial in several homes.`,
      ],
    },

    conclusion: {
      title: "Conclusion",
      paras: [
        `We built a device-free fall detector for AIoT homes and tested how far its accuracy transfers. A ${k(E1.cnn.params)}k-parameter CNN reaches ${n1(E1.cnn.f1)}% macro-F1 on the CSI-Bench random split and runs in ${n2(q.lat_ms)} ms at ${n1(q.size_kB)} kB after INT8 quantization. ` +
        `That score falls to ${n1(f("C2", "cnn").f1)}% on held-out recordings and ${n1(E2.cnn.f1)}% in unseen rooms, and within a room the CNN then barely separates falls from other activities. Normalizing each subcarrier recovers part of the loss, reaching ${n1(f("C6", "cnn").f1)}% in unseen rooms. ` +
        `WiFi fall detection is feasible on the edge, but it is not yet shown to work in a new home, and evaluations that hold out recordings and rooms are needed before such systems are trusted.`,
      ],
    },

    references: [
      "World Health Organization, \"Falls,\" Fact sheet, Apr. 2021. [Online]. Available: https://www.who.int/news-room/fact-sheets/detail/falls",
      "Y. Wang, K. Wu, and L. M. Ni, \"WiFall: Device-free fall detection by wireless networks,\" *IEEE Trans. Mobile Comput.*, vol. 16, no. 2, pp. 581–594, Feb. 2017.",
      "H. Wang, D. Zhang, Y. Wang, J. Ma, Y. Wang, and S. Li, \"RT-Fall: A real-time and contactless fall detection system with commodity WiFi devices,\" *IEEE Trans. Mobile Comput.*, vol. 16, no. 2, pp. 511–526, Feb. 2017.",
      "Y. Ma, G. Zhou, and S. Wang, \"WiFi sensing with channel state information: A survey,\" *ACM Comput. Surv.*, vol. 52, no. 3, pp. 46:1–46:36, Jun. 2019.",
      "J. Yang, X. Chen, H. Zou, C. X. Lu, D. Wang, S. Sun, and L. Xie, \"SenseFi: A library and benchmark on deep-learning-empowered WiFi human sensing,\" *Patterns*, vol. 4, no. 3, p. 100703, Mar. 2023.",
      "Y. Zheng, Y. Zhang, K. Qian, G. Zhang, Y. Liu, C. Wu, and Z. Yang, \"Zero-effort cross-domain gesture recognition with Wi-Fi,\" in *Proc. ACM MobiSys*, 2019, pp. 313–325.",
      "G. Zhu, Y. Hu, W. Gao, W.-H. Wang, B. Wang, and K. J. R. Liu, \"CSI-Bench: A large-scale in-the-wild dataset for multi-task WiFi sensing,\" in *Proc. NeurIPS Datasets and Benchmarks Track*, 2025.",
      "S. M. Hernandez and E. Bulut, \"Lightweight and standalone IoT based WiFi sensing for active repositioning and mobility,\" in *Proc. IEEE WoWMoM*, Cork, Ireland, 2020, pp. 277–286.",
      "B. Jacob, S. Kligys, B. Chen, M. Zhu, M. Tang, A. Howard, H. Adam, and D. Kalenichenko, \"Quantization and training of neural networks for efficient integer-arithmetic-only inference,\" in *Proc. IEEE/CVF CVPR*, 2018, pp. 2704–2713.",
      "OASIS, \"MQTT Version 5.0,\" OASIS Standard, Mar. 2019. [Online]. Available: https://docs.oasis-open.org/mqtt/mqtt/v5.0/mqtt-v5.0.html",
    ],
  };
};
