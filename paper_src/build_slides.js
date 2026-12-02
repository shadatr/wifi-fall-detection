// Seminar deck (16:9). Usage: node build_slides.js <results.json> <figs_dir> <out.pptx>
const path = require("path");
const fs = require("fs");
const pptxgen = require("pptxgenjs");
const [, , resultsPath, figDir, outPath] = process.argv;
const R = JSON.parse(fs.readFileSync(resultsPath, "utf8"));

const THEME = {
  name: "WiFi Fall Sensing", headFontFace: "Cambria", bodyFontFace: "Calibri",
  colors: { dk1: "1B2430", lt1: "FFFFFF", dk2: "0E2A47", lt2: "EEF3F8", accent1: "1B6CA8",
    accent2: "E4572E", accent3: "8FA3B8", accent4: "2E9C8F", accent5: "5B6B7C", accent6: "F2B134",
    hlink: "1B6CA8", folHlink: "5B6B7C" },
};
const HEX = THEME.colors;
const pres = new pptxgen();
pres.layout = "LAYOUT_16x9";               // 10 x 5.625 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "How Far Does WiFi Fall Detection Transfer?";
pres.author = "[Student Name 1], [Student Name 2]";
const C = pres.SchemeColor;
const n1 = (v) => Number(v).toFixed(1);
const n0 = (v) => Number(v).toFixed(0);
const E1 = R.E1, E2 = R.E2, Q = R.E3.INT8, FP = R.E3.FP32, SC = R.shortcut, B = R.E2b, W = R.within, REC = R.recordings;
const MODELS = ["rf", "cnn", "cnn_lstm", "transformer"];
const MNAME = { rf: "Random forest", cnn: "Compact CNN", cnn_lstm: "CNN-LSTM", transformer: "Transformer" };
const f = (c, m) => B[`${c}|${m}`];
const w = (c, m) => W[`${c}|${m}`];
const E2N = "E2 unseen rooms";

// ---------- layouts -------------------------------------------------------------------------
pres.defineSlideMaster({
  title: "TITLE_DARK", background: { color: HEX.dk2 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.6, y: 1.1, w: 8.8, h: 1.8, fontSize: 38, bold: true, align: "left",
      color: C.background1, valign: "bottom", fontFace: "Cambria" }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.6, y: 3.05, w: 8.8, h: 2.1, fontSize: 16, align: "left",
      color: "C9D6E3", valign: "top" }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT", background: { color: HEX.lt1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.5, y: 0.28, w: 9.0, h: 0.8, fontSize: 26, bold: true, align: "left",
      color: C.text2, valign: "middle", fontFace: "Cambria" }, text: "" } },
  ],
  slideNumber: { x: 9.2, y: 5.2, w: 0.5, h: 0.3, fontSize: 10, color: "8FA3B8" },
});

let section = null;
function open(sectionTitle) { if (sectionTitle !== section) { pres.addSection({ title: sectionTitle }); section = sectionTitle; } }
function slide(sectionTitle, title, notes) {
  open(sectionTitle);
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle });
  s.addText(title, { placeholder: "title" });
  s.addNotes(notes);
  return s;
}
const text = (s, t, o) => s.addText(t, Object.assign({ isTextBox: true, fontSize: 15, color: C.text1, valign: "top",
  margin: 0, paraSpaceAfter: 6 }, o));
const bullets = (s, items, o) => text(s, items.map((t, i) => ({ text: t,
  options: { bullet: { indent: 14 }, breakLine: i < items.length - 1 } })), o);
const card = (s, x, y, cw, h, fill, name) => s.addShape(pres.shapes.ROUNDED_RECTANGLE,
  { x, y, w: cw, h, rectRadius: 0.08, fill: { color: fill }, line: { color: fill }, objectName: name });
function stat(s, x, y, sw, big, label, color, size) {
  text(s, big, { x, y, w: sw, h: 0.75, fontSize: size || 38, bold: true, color: color || C.accent1, fontFace: "Cambria", valign: "bottom" });
  text(s, label, { x, y: y + 0.8, w: sw, h: 0.7, fontSize: 13, color: C.accent5 });
}
const img = (s, file, o) => s.addImage(Object.assign({ path: path.join(figDir, file), altText: o.alt }, o));
const chartBase = (title) => ({
  showTitle: !!title, title, titleFontSize: 12, titleColor: HEX.dk2, titleFontFace: "+mn-lt",
  catAxisLabelColor: HEX.accent5, valAxisLabelColor: HEX.accent5, catAxisLabelFontSize: 11, valAxisLabelFontSize: 10,
  catAxisLabelFontFace: "+mn-lt", valAxisLabelFontFace: "+mn-lt", dataLabelFontFace: "+mn-lt", legendFontFace: "+mn-lt",
  valGridLine: { color: "DDE4EC", size: 0.5 }, catGridLine: { style: "none" }, dataLabelFontSize: 11,
  dataLabelColor: HEX.dk1, legendFontSize: 11, legendColor: HEX.dk1,
});

// 1 title
open("Introduction");
{
  const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Introduction" });
  s.addText("Can your WiFi router really tell if someone falls?", { placeholder: "title" });
  s.addText([
    { text: "Recording leakage and room shift in a lightweight edge-AI fall detector", options: { breakLine: true } },
    { text: " ", options: { breakLine: true, fontSize: 8 } },
    { text: "[Student Name 1]  ·  [Student Name 2]", options: { breakLine: true, color: "FFFFFF" } },
    { text: "AIoT course project  ·  [Course code]  ·  [Date]", options: { fontSize: 13 } },
  ], { placeholder: "body" });
  s.addNotes("Introduce ourselves. Say the plan: we built a WiFi fall detector that scored 95% on a public benchmark, then tested whether that number means what it seems to mean. It does not, and we will show why.");
}
// 2 problem
{
  const s = slide("Introduction", "Falls are deadly when no one notices",
    "WHO figures. Stress the long lie: the hours on the floor before help comes can matter as much as the injury.");
  card(s, 0.5, 1.35, 4.2, 3.6, HEX.lt2, "stat card");
  stat(s, 0.85, 1.55, 3.6, "684,000", "deaths from falls worldwide every year (WHO)", C.accent2);
  stat(s, 0.85, 3.1, 3.6, "2nd", "leading cause of unintentional injury death", C.accent1);
  bullets(s, ["Older adults living alone may lie on the floor for hours", "An automatic alert within seconds shortens that \"long lie\"", "The detector must work all day, without anyone doing anything"],
    { x: 5.1, y: 1.55, w: 4.4, h: 3.2, fontSize: 17, paraSpaceAfter: 14 });
}
// 3 options
{
  const s = slide("Introduction", "Three ways to detect a fall",
    "Cameras are accurate but invasive. Wearables fail when not worn or charged. WiFi sensing needs nothing new in the room, which is why it is attractive, if it works.");
  [["Camera", ["Accurate", "Video in bedroom and bathroom", "Needs line of sight"]],
   ["Wearable", ["Cheap and simple", "Must be worn and charged", "Often forgotten at night"]],
   ["WiFi CSI (ours)", ["Uses radios already at home", "No video, nothing to wear", "Does it really work? Our question"]]].forEach(([h, items], i) => {
    const x = 0.5 + i * 3.05;
    card(s, x, 1.35, 2.85, 3.65, i === 2 ? "E3EEF8" : HEX.lt2, `option ${h}`);
    text(s, h, { x: x + 0.25, y: 1.55, w: 2.4, h: 0.5, fontSize: 19, bold: true, color: i === 2 ? C.accent1 : C.text2, fontFace: "Cambria" });
    bullets(s, items, { x: x + 0.25, y: 2.2, w: 2.4, h: 2.6, fontSize: 15, paraSpaceAfter: 10 });
  });
}
// 4 CSI
{
  const s = slide("Introduction", "WiFi chips report how the signal arrives",
    "CSI is channel state information: for each subcarrier and antenna link, how strongly the signal arrived. A moving body changes it. Point at the horizontal bands: they stay stable through a clip and differ between clips. Remember these, they come back later. These are two examples, not proof.");
  bullets(s, ["CSI: signal strength per subcarrier and antenna link", "A moving body bends and blocks signal paths", "Our input: 5 s windows, 232 features (4 links × 58 subcarriers)", "Note the horizontal bands: they will matter later"],
    { x: 0.5, y: 1.4, w: 3.9, h: 3.4, fontSize: 15, paraSpaceAfter: 12 });
  img(s, "fig_csi.png", { x: 4.6, y: 1.4, w: 5.0, h: 5.0 * 0.5, alt: "CSI amplitude heatmaps of one fall and one non-fall clip from room E24" });
  text(s, "Real CSI from CSI-Bench, room E24 (normalized amplitude)", { x: 4.6, y: 4.0, w: 5.0, h: 0.4, fontSize: 11, color: C.accent5 });
}
// 5 system
{
  const s = slide("Method", "Our AIoT system keeps raw data at home",
    "Walk through the stages. Privacy point: raw CSI never leaves the house, only a tiny alert message.");
  img(s, "fig_arch.png", { x: 0.5, y: 1.25, w: 5.6, h: 5.6 * 439 / 814, alt: "Architecture: sensor node, edge gateway, MQTT broker, caregiver" });
  bullets(s, ["Sensing: commodity WiFi or a low-cost ESP32 board", "Edge gateway runs an INT8 model on each 5 s window", "Only an MQTT alert leaves the home"],
    { x: 6.4, y: 1.5, w: 3.1, h: 3.3, fontSize: 15, paraSpaceAfter: 12 });
}
// 6 dataset
{
  const s = slide("Method", "Dataset: CSI-Bench fall subset (NeurIPS 2025)",
    "Real homes and offices, video-labelled. Point at the chart: rooms are very unbalanced. E22 is nearly all falls on the HP device and E23 mostly non-falls. This matters later.");
  [["6,700", "5-second clips"], ["6", "rooms"], ["17", "people"], ["2", "WiFi devices"]].forEach(([b, l], i) => {
    text(s, b, { x: 0.5, y: 1.3 + i * 0.95, w: 1.6, h: 0.6, fontSize: 30, bold: true, color: C.accent1, fontFace: "Cambria", valign: "bottom" });
    text(s, l, { x: 2.15, y: 1.55 + i * 0.95, w: 1.6, h: 0.4, fontSize: 14, color: C.accent5 });
  });
  const rooms = ["E21", "E22", "E23", "E24", "E25", "E26"];
  s.addChart(pres.charts.BAR, [{ name: "Fall", labels: rooms, values: [277, 1509, 497, 422, 65, 0] }, { name: "Non-fall", labels: rooms, values: [164, 222, 3182, 277, 59, 26] }],
    Object.assign(chartBase("Clips per room"), { x: 4.0, y: 1.25, w: 5.6, h: 3.85, barDir: "col", barGrouping: "stacked",
      chartColors: [HEX.accent2, HEX.accent3], showLegend: true, legendPos: "b", valAxisMaxVal: 4000 }));
}
// 7 model
{
  const s = slide("Method", "A compact model built for the edge",
    "Three convolution blocks, global pooling, two outputs. Baselines: random forest on 84 handcrafted features, CNN-LSTM, small Transformer. Everything has three random seeds.");
  ["Input\n250 × 232", "Conv 32\nk=5", "Conv 64\nk=5", "Conv 64\nk=5", "Pool +\ndropout", "Fall /\nno fall"].forEach((t, i) => {
    const x = 0.5 + i * 1.55;
    s.addShape(pres.shapes.ROUNDED_RECTANGLE, { x, y: 1.35, w: 1.3, h: 0.95, rectRadius: 0.08,
      fill: { color: i === 5 ? HEX.accent2 : (i === 0 ? HEX.lt2 : "E3EEF8") }, line: { color: i === 5 ? HEX.accent2 : HEX.accent1, width: 1 }, objectName: `layer ${i}` });
    text(s, t, { x, y: 1.35, w: 1.3, h: 0.95, fontSize: 13, align: "center", valign: "middle", color: i === 5 ? C.background1 : C.text1, bold: i === 5 });
    if (i < 5) s.addShape(pres.shapes.LINE, { x: x + 1.32, y: 1.82, w: 0.21, h: 0, line: { color: HEX.accent5, width: 1.25, endArrowType: "triangle" } });
  });
  const ps = ["cnn", "cnn_lstm", "transformer"];
  s.addChart(pres.charts.BAR, [{ name: "Parameters (thousands)", labels: ps.map((m) => MNAME[m]), values: ps.map((m) => +(E1[m].params / 1000).toFixed(1)) }],
    Object.assign(chartBase("Parameters (thousands)"), { x: 0.5, y: 2.6, w: 5.2, h: 2.55, barDir: "bar", catAxisOrientation: "maxMin",
      chartColors: ps.map((m) => (m === "cnn" ? HEX.accent1 : HEX.accent3)), showValue: true, dataLabelPosition: "outEnd",
      showLegend: false, valAxisHidden: true, valGridLine: { style: "none" } }));
  bullets(s, ["Adam, class weights, early stopping", "3 random seeds for every result", "Baselines: random forest, CNN-LSTM, Transformer"],
    { x: 6.0, y: 2.75, w: 3.5, h: 2.3, fontSize: 14, paraSpaceAfter: 10 });
}
// 8 E1
{
  const s = slide("Results", `The official split says ${n0(E1.cnn.f1)}%. Are we done?`,
    "This matches the 92 to 95 percent published for this benchmark. Our CNN ties the Transformer with fewer parameters. If we stopped here, the paper would say compact models solve WiFi fall detection. Pause here.");
  s.addChart(pres.charts.BAR, [{ name: "Macro-F1 (%)", labels: MODELS.map((m) => MNAME[m]), values: MODELS.map((m) => +E1[m].f1.toFixed(1)) }],
    Object.assign(chartBase("Macro-F1 on the official test split (%)"), { x: 0.5, y: 1.2, w: 5.8, h: 3.95, barDir: "col",
      chartColors: MODELS.map((m) => (m === "cnn" ? HEX.accent1 : HEX.accent3)), showValue: true, dataLabelPosition: "outEnd",
      showLegend: false, valAxisMinVal: 0, valAxisMaxVal: 100 }));
  card(s, 6.6, 1.3, 2.9, 3.75, HEX.lt2, "E1 card");
  stat(s, 6.85, 1.4, 2.45, `${n1(E1.cnn.sens)}%`, "of falls detected", C.accent1, 32);
  stat(s, 6.85, 2.95, 2.45, `${n1(E1.cnn.fa)}%`, "false alarms", C.accent2, 32);
}
// 9 edge
{
  const s = slide("Results", "Edge deployment works: small, fast, no loss",
    "Post-training full-integer quantization. Latency is single-threaded on an Apple M4 laptop CPU as a stand-in for a gateway; we did not measure real gateway hardware. This part of the project succeeds, and it stays true after the next slides.");
  [[`${n0(FP.size_kB)} → ${n0(Q.size_kB)} kB`, "model size", C.accent1],
   [`${FP.lat_ms.toFixed(2)} → ${Q.lat_ms.toFixed(2)} ms`, "per 5 s window (1 CPU thread)", C.accent4],
   [`${n1(FP.f1)} → ${n1(Q.f1)}%`, "macro-F1, official split", C.accent2]].forEach(([big, lab, col], i) => {
    const x = 0.5 + i * 3.05;
    card(s, x, 1.45, 2.85, 2.2, HEX.lt2, `edge card ${i}`);
    text(s, big, { x: x + 0.1, y: 1.7, w: 2.65, h: 0.8, fontSize: 21, bold: true, color: col, fontFace: "Cambria", align: "center", valign: "middle" });
    text(s, lab, { x: x + 0.2, y: 2.6, w: 2.45, h: 0.8, fontSize: 14, color: C.accent5, align: "center" });
  });
  text(s, "FP32 → INT8, mean over seeds. The alert path is ready. The question is what it is alerting on.", { x: 0.5, y: 4.0, w: 9.0, h: 0.9, fontSize: 16 });
}
// 10 demo
{
  const s = slide("Results", "Live demo: same pipeline, two rooms",
    "Run: python demo_fall_alert.py --act 1, then --act 2. Clips were chosen at random, not hand-picked. Act 1: official test clips. Act 2: a room the model never saw. Backup if the network fails: add --dry-run, which prints alerts instead of sending them.");
  [["Act 1: official test clips", "Rooms and recordings seen in training", "20 / 20", "10 of 10 falls caught", HEX.accent1, C.accent1],
   ["Act 2: room E23, never seen", "Same pipeline, new room", "9 / 20", "1 of 10 falls caught", HEX.accent2, C.accent2]].forEach(([h, sub, big, lab, _, col], i) => {
    const x = 0.5 + i * 4.6;
    card(s, x, 1.35, 4.4, 3.6, i === 0 ? "E3EEF8" : "FBE9E4", `demo ${i}`);
    text(s, h, { x: x + 0.3, y: 1.55, w: 3.8, h: 0.45, fontSize: 18, bold: true, color: C.text2, fontFace: "Cambria" });
    text(s, sub, { x: x + 0.3, y: 2.0, w: 3.8, h: 0.4, fontSize: 14, color: C.accent5 });
    text(s, big, { x: x + 0.3, y: 2.55, w: 3.8, h: 1.1, fontSize: 54, bold: true, color: col, fontFace: "Cambria", valign: "middle" });
    text(s, lab, { x: x + 0.3, y: 3.8, w: 3.8, h: 0.5, fontSize: 16 });
  });
}
// 11 why
{
  const s = slide("Results", "Why? The score has shortcuts that are not falls",
    `Clips are cut from continuous recordings. Every official test clip shares a recording with training clips. One recording holds one activity, so recognizing the recording gives the label. Neighbouring clips correlate at ${REC.corr_adjacent.toFixed(2)}, clips from another recording of the same person, activity and room at ${REC.corr_other_recording.toFixed(2)}. Rooms are also a shortcut: the room name alone gets ${n1(SC.room_only_acc_all)} percent. Recordings are inferred from session IDs, not documented.`);
  card(s, 0.5, 1.35, 4.4, 3.65, HEX.lt2, "recording card");
  text(s, "Shortcut 1: the recording", { x: 0.8, y: 1.5, w: 3.9, h: 0.4, fontSize: 17, bold: true, color: C.text2, fontFace: "Cambria" });
  stat(s, 0.8, 1.9, 3.9, `${n0(REC.leak_pct)}%`, "of test clips share a recording with training clips", C.accent2);
  text(s, `${n0(REC.n_recordings)} recordings in 6,700 clips. One recording holds one activity.`, { x: 0.8, y: 3.75, w: 3.8, h: 0.9, fontSize: 14 });
  card(s, 5.1, 1.35, 4.4, 3.65, "FBE9E4", "room card");
  text(s, "Shortcut 2: the room", { x: 5.4, y: 1.5, w: 3.9, h: 0.4, fontSize: 17, bold: true, color: C.text2, fontFace: "Cambria" });
  stat(s, 5.4, 1.9, 3.9, `${n1(SC.room_only_acc_all)}%`, "accuracy from the room name alone, with no WiFi data", C.accent2);
  text(s, `A random forest identifies the room from CSI in ${n1(SC.room_from_csi_acc)}% of clips.`, { x: 5.4, y: 3.75, w: 3.8, h: 0.9, fontSize: 14 });
}
// 12 ladder F1
const rung = [["C1", "Random clips"], ["C2", "Whole recordings"], ["C3", "Whole people"], [E2N, "Whole rooms"]];
{
  const s = slide("Results", "Hold out more, and the score falls away",
    `First, the positive control: random clips through the same code give ${n1(f("C1", "cnn").f1)} percent, so this is not a bug. Then recordings and people cost the CNN about 25 points, and rooms take it below the 50 percent of guessing. The ranking also flips: the forest beats the CNN once the leak is gone. Next slide tests whether that forest score is real.`);
  s.addChart(pres.charts.BAR, ["cnn", "rf"].map((m) => ({ name: MNAME[m], labels: rung.map((r) => r[1]), values: rung.map(([c]) => +f(c, m).f1.toFixed(1)) })),
    Object.assign(chartBase("Macro-F1 (%) by what is held out"), { x: 0.5, y: 1.15, w: 9.0, h: 4.05, barDir: "col", barGrouping: "clustered",
      chartColors: [HEX.accent1, HEX.accent3], showValue: true, dataLabelPosition: "outEnd", showLegend: true, legendPos: "b", valAxisMinVal: 0, valAxisMaxVal: 100 }));
}
// 13 within-room
{
  const s = slide("Results", "Inside a room, the models barely see falls",
    `Our metric: score each room separately, as balanced accuracy, then average. A rule that only knows the room scores exactly 50. On this metric the CNN goes from ${n1(w("C1", "cnn").bal)} to ${n1(w("C2", "cnn").bal)} once recordings are held out, which is chance. The forest's 82 percent pooled score becomes ${n1(w("C2", "rf").bal)}, so much of it appears to be room recognition.`);
  s.addChart(pres.charts.BAR, ["cnn", "rf"].map((m) => ({ name: MNAME[m], labels: rung.map((r) => r[1]), values: rung.map(([c]) => +w(c, m).bal.toFixed(1)) })),
    Object.assign(chartBase("Within-room balanced accuracy (%): the room-only rule scores 50"), { x: 0.5, y: 1.15, w: 6.2, h: 4.05, barDir: "col", barGrouping: "clustered",
      chartColors: [HEX.accent1, HEX.accent3], showValue: true, dataLabelPosition: "outEnd", showLegend: true, legendPos: "b", valAxisMinVal: 0, valAxisMaxVal: 100, catAxisLabelFontSize: 10 }));
  card(s, 6.9, 1.3, 2.6, 3.75, "FBE9E4", "chance card");
  stat(s, 7.1, 1.4, 2.25, `${n1(w("C2", "cnn").bal)}%`, "CNN on held-out recordings: chance", C.accent2, 32);
  text(s, "A pooled score can reward knowing the room. This metric cannot.", { x: 7.1, y: 3.25, w: 2.25, h: 1.6, fontSize: 14 });
}
// 14 remedies
{
  const s = slide("Results", "What helps: removing the static fingerprint",
    `Balancing rooms and classes changed nothing. Normalizing each subcarrier over time removes the horizontal bands from earlier, and unseen-room F1 rises from ${n1(E2.cnn.f1)} to ${n1(f("C6", "cnn").f1)}. So some transferable signal exists. Be honest: we chose this after looking at the data, so it is exploratory, and it still misses too many falls.`);
  const lab = ["Original", "Balanced training", "Per-subcarrier norm."];
  s.addChart(pres.charts.BAR, [{ name: "Macro-F1 (%)", labels: lab, values: [+E2.cnn.f1.toFixed(1), +f("C4", "cnn").f1.toFixed(1), +f("C6", "cnn").f1.toFixed(1)] }],
    Object.assign(chartBase("CNN on unseen rooms, macro-F1 (%)"), { x: 0.5, y: 1.2, w: 5.6, h: 3.95, barDir: "col",
      chartColors: [HEX.accent3, HEX.accent3, HEX.accent1], showValue: true, dataLabelPosition: "outEnd", showLegend: false, valAxisMinVal: 0, valAxisMaxVal: 100 }));
  bullets(s, [`False alarms: ${n1(E2.cnn.fa)}% → ${n1(f("C6", "cnn").fa)}%`, `Within-room: ${n1(w(E2N, "cnn").bal)}% → ${n1(w("C6", "cnn").bal)}%`, `Still misses ${n0(100 - f("C6", "cnn").sens)}% of falls`, "Exploratory: chosen after seeing the data"],
    { x: 6.4, y: 1.5, w: 3.1, h: 3.5, fontSize: 15, paraSpaceAfter: 12 });
}
// 15 ablation
{
  const rows = R.E4;
  const s = slide("Results", "Low rate is fine; a cheap receiver is not",
    "These are on the official split, so read the differences, not the absolute values. 50 Hz loses nothing. One link costs a little. The HP model catches almost no falls on the ESP32. ESP32-only has just 75 test clips, and all ESP32 clips come from one room.");
  s.addChart(pres.charts.BAR, [{ name: "Macro-F1 (%)", labels: rows.map((r) => `${r.config}: ${r.setting} → ${r.test}`), values: rows.map((r) => +r.f1.toFixed(1)) }],
    Object.assign(chartBase("Compact CNN, macro-F1 on the official split (%)"), { x: 0.5, y: 1.2, w: 9.0, h: 3.95, barDir: "bar",
      chartColors: rows.map((r) => (/ESP32/.test(r.test) ? HEX.accent2 : HEX.accent1)), showValue: true, dataLabelPosition: "outEnd", showLegend: false,
      valAxisMinVal: 0, valAxisMaxVal: 100, catAxisLabelFontSize: 10, catAxisOrientation: "maxMin" }));
}
// 16 limits
{
  const s = slide("Conclusion", "Limitations and future work",
    "Be upfront: recordings are inferred, rooms are few, and there is no live trial. Our recommendation goes to the whole field: report grouped splits and a room-only baseline next to any random-split score.");
  [["Limits of the data", "Recordings inferred from IDs. Few recordings per class and room, only 6 rooms, ESP32 in one room."],
   ["Limits of the study", "Replayed recordings, no live trial. Latency on a laptop CPU. The normalization gain is exploratory."],
   ["Future work", "Confirm on independent data. Room-invariant training. A live ESP32 trial in several homes."]].forEach(([h, t], i) => {
    const x = 0.5 + i * 3.05;
    card(s, x, 1.4, 2.85, 3.4, i === 2 ? "E3EEF8" : HEX.lt2, `limit ${i}`);
    text(s, h, { x: x + 0.25, y: 1.65, w: 2.4, h: 0.5, fontSize: 18, bold: true, color: i === 2 ? C.accent1 : C.text2, fontFace: "Cambria" });
    text(s, t, { x: x + 0.25, y: 2.3, w: 2.4, h: 2.3, fontSize: 15 });
  });
}
// 17 close
{
  open("Conclusion");
  const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Conclusion" });
  s.addText("95% on paper, not yet in a new home", { placeholder: "title" });
  const pts = [`Edge side works: ${n0(Q.size_kB)} kB, ${Q.lat_ms.toFixed(2)} ms, no accuracy loss`, `Official ${n0(E1.cnn.f1)}% falls to ${n0(f("C2", "cnn").f1)}% on new recordings and ${n0(E2.cnn.f1)}% in new rooms`, "Report grouped splits, a room-only baseline and a within-room metric", "Thank you. Questions?"];
  s.addText(pts.map((t, i) => ({ text: t, options: { bullet: i < 3 ? { indent: 16 } : false, breakLine: i < pts.length - 1, bold: i === 3, color: i === 3 ? "FFFFFF" : undefined } })), { placeholder: "body" });
  s.addNotes("Recap the three points, then open for questions.");
}

pres.writeFile({ fileName: outPath }).then(async () => {
  const { applyTheme } = require(process.env.PPTX_SKILL + "/scripts/apply_theme.js");
  await applyTheme(outPath, THEME);
  console.log("wrote", outPath);
});
