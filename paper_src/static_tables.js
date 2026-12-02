// Tables whose content does not depend on experiment results.
module.exports = {
  related: {
    caption: "Comparison with Related CSI Sensing Work",
    header: ["Work", "Task", "Model", "Main focus"],
    widths: [1150, 1000, 1350, 1540],
    rows: [
      ["WiFall [2]", "Fall", "One-class SVM, RF", "Device-free fall features"],
      ["RT-Fall [3]", "Fall", "Phase difference + SVM", "Real-time segmentation"],
      ["SenseFi [5]", "Activity, gesture", "MLP to Transformer", "DL benchmark, model cost"],
      ["Widar3.0 [6]", "Gesture", "Velocity profile + DNN", "Cross-domain robustness"],
      ["CSI-Bench [7]", "Multi-task, fall", "MLP to ViT", "In-the-wild benchmark"],
      ["**This work**", "**Fall**", "**Compact CNN, INT8**", "**Evaluation validity, edge cost**"],
    ],
  },
  dataset: {
    caption: "CSI-Bench Fall Subset per Environment (Clips)",
    header: ["Env.", "Users", "HP fall", "HP non-fall", "ESP32 fall", "ESP32 non-fall"],
    widths: [620, 620, 860, 980, 900, 1060],
    rows: [
      ["E21", "2", "277", "164", "–", "–"],
      ["E22", "10", "1,232", "5", "277", "217"],
      ["E23", "8", "497", "3,182", "–", "–"],
      ["E24", "4", "422", "277", "–", "–"],
      ["E25", "1", "65", "59", "–", "–"],
      ["E26", "1", "0", "26", "–", "–"],
      ["**Total**", "**17**", "**2,493**", "**3,713**", "**277**", "**217**"],
    ],
  },
};
