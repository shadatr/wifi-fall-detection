// Paper text that does not depend on experimental results (Sections I-IV).
// Each section: {title, paras: [string | {sub: "A. ..."} | {bullets: [...]} | {table: key} | {figure: key}]}
module.exports = {
  intro: {
    title: "Introduction",
    paras: [
      "Falls are a major threat to older adults who live alone. The World Health Organization ranks falls as the second leading cause of unintentional injury death worldwide, with an estimated 684,000 deaths each year [1]. Many of the worst outcomes follow a long lie, when a person who has fallen cannot call for help. Automatic fall detection that raises an alert within seconds can shorten that time.",
      "Current detectors fall into three groups. Camera systems are accurate but intrude on privacy in bedrooms and bathrooms. Wearable sensors avoid cameras, but they only work when the device is worn and charged, which is a known weakness for people with memory problems. A third option is device-free radio sensing. When a person moves, the WiFi signals that already fill a home are reflected and absorbed differently. Commodity WiFi chipsets report these changes per subcarrier as channel state information (CSI), so the existing network can act as a motion sensor without anything being worn or recorded on video [2], [4].",
      "CSI fall detectors often report accuracies above 90% [2], [3], [7]. A deployed detector, however, will always be installed in a new home and will watch a new person. If test clips share a room or even a continuous recording with the training data, a high score may reflect memory of that recording rather than knowledge of what a fall looks like. We show that this risk is concrete in a recent public benchmark. Its random split places clips from one continuous recording on both sides of the split, and the share of falls differs so strongly between rooms that the room alone predicts most labels.",
      "This paper studies CSI fall detection as an Artificial Intelligence of Things (AIoT) problem, where inference must run on a low-cost edge device and only an alert leaves the home. Our contributions are:",
      {bullets: [
        "A complete edge pipeline around a compact 1D convolutional network with fewer than 70k parameters, compared against a random forest on handcrafted features, a CNN-LSTM and a small Transformer on the public CSI-Bench fall dataset [7].",
        "An evaluation ladder that holds out clips, whole recordings, whole people and whole rooms in turn, with a positive control for the evaluation code, showing how much of the reported accuracy survives each step.",
        "A within-room balanced accuracy metric, on which a rule that knows only the room scores exactly 50%, so that fall discrimination can be separated from room recognition.",
        "An edge-deployment study of full-integer (INT8) quantization [9] with model size, single-window latency and accuracy, together with ablations on sampling rate, antenna links and a low-cost ESP32 receiver [8].",
      ]},
      "Section II reviews related work. Section III describes the AIoT system, and Section IV the dataset and models. Section V reports the experiments, Section VI discusses limitations, and Section VII concludes.",
    ],
  },
  related: {
    title: "Related Work",
    paras: [
      "WiFi sensing with CSI has been surveyed by Ma et al. [4], who group methods into model-based approaches, which relate signal changes to physical motion, and learning-based approaches, which learn the mapping from data. Fall detection was one of the first applications. WiFall [2] extracted statistical features from CSI amplitude and classified them with a one-class SVM and a random forest. RT-Fall [3] used the phase difference between two receive antennas and a sharp drop in signal power at the end of a fall to segment and recognize falls in real time.",
      "Deep learning has since become the default. SenseFi [5] benchmarked MLP, CNN, recurrent and Transformer models on several public CSI datasets and compared their size and computational cost. CSI-Bench [7] is a large in-the-wild benchmark recorded with commercial edge devices in 26 environments. It provides a dedicated fall-detection subset with baselines that reach 92–95% accuracy on its random split.",
      "Cross-domain robustness is the known weak point of CSI sensing, because the signal depends on room geometry, furniture and device placement. Widar3.0 [6] addressed this for gesture recognition with a domain-independent velocity profile and reported cross-domain accuracy of 82.6–92.4%. For fall detection, evaluations that hold out whole rooms or recordings appear less often than random splits. Table I summarizes how our study differs from the work above.",
      {table: "related"},
    ],
  },
  system: {
    title: "AIoT System Architecture",
    paras: [
      "Fig. 1 shows the system. A sensing node, either a commodity access point or a low-cost ESP32 board running an open CSI toolkit [8], captures CSI at 100 Hz. An edge gateway in the home buffers 5 s windows, preprocesses them and runs the quantized classifier. When a fall is detected, the gateway publishes a small JSON message over MQTT [10] to a broker, and a caregiver's phone receives it as a notification. Raw CSI never leaves the home. Only the alert does, which limits the privacy exposure to the fact that a fall occurred.",
      {figure: "arch"},
      "The model is trained offline on labelled CSI and then converted to an 8-bit TensorFlow Lite model for the gateway. For this study the sensing node is replaced by recorded CSI from the benchmark. A demonstration script replays these clips through the INT8 model and publishes MQTT alerts.",
    ],
  },
  method: {
    title: "Dataset and Method",
    paras: [
      {sub: "A. Dataset"},
      "We use the fall-detection subset of CSI-Bench [7]. It contains 6,700 clips of 5 s (2,770 falls and 3,930 non-fall activities) from 17 users in six environments, E21–E26. Most clips come from an HP device with a 2×2 802.11ac chipset (four spatial links × 58 subcarriers = 232 amplitude features at 100 Hz). A further 494 clips come from an ESP32 receiver with one link and 64 subcarriers. Labels were annotated from synchronized video. Table II shows the composition per environment. It is highly unbalanced: E22 (HP) contains almost only falls, E23 mostly non-falls and E26 no falls at all. The ESP32 clips were all recorded in E22. The clips are not independent. Session identifiers step by 1000 inside a continuous capture, which gives 158 inferred recordings, and because a recording covers one activity, its identity determines the label of all its clips.",
      {table: "dataset"},
      {sub: "B. Preprocessing"},
      "Each clip is a matrix of 500 time steps × up to 232 amplitude features. Impulsive outliers are replaced by the local median with a Hampel filter (window 7, threshold 3σ). A fourth-order Butterworth low-pass filter at 10 Hz removes high-frequency noise, since body motion during a fall lies mainly below this frequency. The clip is then downsampled to 50 Hz (250 steps), z-score normalized over its real features and zero-padded to 232 features so that ESP32 clips share the input format.",
      {sub: "C. Models"},
      "Random forest (RF): 84 handcrafted features, 21 per antenna link. They describe temporal variability per subcarrier, motion energy from first differences, distribution shape (skewness, kurtosis) and the share of spectral energy in five bands between 0 and 25 Hz. The forest has 400 trees with balanced class weights.",
      "Compact 1D-CNN (proposed): the 232 features are treated as channels and time as the sequence axis. Three blocks of Conv1D (kernel 5; 32, 64 and 64 filters), batch normalization, ReLU and max-pooling are followed by global average pooling, dropout of 0.3 and a softmax output. The model has 68,610 parameters.",
      "CNN-LSTM: two convolutional blocks (32 and 64 filters) followed by an LSTM with 64 units (80,898 parameters). Small Transformer: average pooling to 125 tokens, a 1×1 projection to 64 dimensions, learned position embeddings and two encoder blocks with four attention heads (89,986 parameters).",
      {sub: "D. Training and Evaluation"},
      "Neural models are trained with Adam (learning rate 10⁻³, batch 64) and class-weighted cross-entropy for up to 40 epochs. The learning rate is halved when validation loss stalls for three epochs, and early stopping (patience 8, active from epoch 10) restores the best weights. Every configuration is repeated with three seeds, and we report the mean ± standard deviation.",
      "We report accuracy, macro-F1, sensitivity (the share of falls detected) and false-alarm rate (the share of non-fall clips flagged as falls). E1 uses the official random split (70/15/15). E2 uses leave-one-environment-out (LOEO): for each room, models are trained on the other five rooms, with 15% held out for validation, and tested on the held-out room. Because some rooms contain only one class, E2 pools the predictions from all six folds before computing the metrics. Every clip is thus predicted by a model that never saw its room.",
      "E2b explains the difference between E1 and E2 with the CNN and RF. C1 holds out random clips through the E2 code path as a positive control. C2 holds out whole recordings and C3 whole people, each with five grouped folds and a validation set that shares no recording with training. C4 repeats E2 with sample weights that equalize every room-class pair. C5 and C6 repeat C2 and E2 with each subcarrier z-scored over time within the clip, which removes its static level.",
      "Pooled scores can still reward recognizing the room, so we also report within-room balanced accuracy. Each room-device group with at least 10 clips of both classes (E21, E23, E24 and E25 on HP, and E22 on ESP32) is scored separately as the mean of sensitivity and specificity, and the groups are averaged. A rule that knows only the room scores exactly 50% on this metric.",
    ],
  },
};
