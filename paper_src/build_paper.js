// Builds the IEEE-style conference paper (.docx) from static text, result-dependent text and figures.
// Usage: node build_paper.js <results.json> <figures_dir> <out.docx>
const fs = require("fs");
const path = require("path");
const d = require("docx");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun, AlignmentType,
  WidthType, BorderStyle, SectionType, ShadingType, LevelFormat, VerticalAlign,
} = d;

const [, , resultsPath, figDir, outPath] = process.argv;
const R = JSON.parse(fs.readFileSync(resultsPath, "utf8"));
const S = require("./static_sections.js");
const D = require("./dynamic_sections.js")(R);

const FONT = "Times New Roman";
const COL_W = 5040;                         // one column, DXA (3.5 in)
const PT = (p) => p * 2;                    // half-points
const ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII"];
const TABLE_ROMAN = ["I", "II", "III", "IV", "V", "VI"];
let tableNo = 0, figNo = 0;

// --- inline markup: **bold**, *italic*, ^sup^ ------------------------------------------
function runs(text, base = {}) {
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|\^[^^]+\^)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), font: FONT, ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), font: FONT, ...base, bold: true }));
    else if (t.startsWith("*")) out.push(new TextRun({ text: t.slice(1, -1), font: FONT, ...base, italics: true }));
    else out.push(new TextRun({ text: t.slice(1, -1), superScript: true, font: FONT, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), font: FONT, ...base }));
  return out;
}

const body = (text) => new Paragraph({
  children: runs(text, { size: PT(10) }), alignment: AlignmentType.JUSTIFIED,
  indent: { firstLine: 202 }, spacing: { after: 0, line: 230 },
});
const heading = (i, title) => new Paragraph({
  children: [new TextRun({ text: `${ROMAN[i]}. ${title}`, font: FONT, size: PT(10), smallCaps: true })],
  alignment: AlignmentType.CENTER, spacing: { before: 160, after: 80 }, keepNext: true,
});
const subheading = (title) => new Paragraph({
  children: [new TextRun({ text: title, font: FONT, size: PT(10), italics: true })],
  spacing: { before: 100, after: 40 }, keepNext: true,
});
const bullet = (text) => new Paragraph({
  children: runs(text, { size: PT(10) }), alignment: AlignmentType.JUSTIFIED,
  numbering: { reference: "bullets", level: 0 }, spacing: { after: 0, line: 230 },
});

// --- tables --------------------------------------------------------------------------------
const thin = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
const none = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
function table(spec) {
  const n = spec.header.length;
  const widths = spec.widths || Array(n).fill(Math.floor(COL_W / n));
  const total = widths.reduce((a, b) => a + b, 0);
  const cell = (t, i, isHead, isLast, bold) => new TableCell({
    width: { size: widths[i], type: WidthType.DXA },
    margins: { top: 20, bottom: 20, left: 50, right: 50 },
    verticalAlign: VerticalAlign.CENTER,
    borders: { top: isHead ? thin : none, bottom: isHead || isLast ? thin : none, left: none, right: none },
    shading: bold ? { type: ShadingType.CLEAR, fill: "EDEDED", color: "auto" } : undefined,
    children: [new Paragraph({
      keepNext: !isLast, keepLines: true,
      alignment: i === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
      children: runs(String(t), { size: PT(8), bold: isHead || bold }),
    })],
  });
  const rows = [new TableRow({ tableHeader: true, children: spec.header.map((h, i) => cell(h, i, true, false, false)) })];
  spec.rows.forEach((r, ri) => rows.push(new TableRow({
    cantSplit: true,
    children: r.map((t, i) => cell(t, i, false, ri === spec.rows.length - 1, (spec.highlight || []).includes(ri))),
  })));
  const no = TABLE_ROMAN[tableNo++];
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 120, after: 0 }, keepNext: true,
      children: [new TextRun({ text: `TABLE ${no}`, font: FONT, size: PT(8), smallCaps: true })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 60 }, keepNext: true,
      children: [new TextRun({ text: spec.caption, font: FONT, size: PT(8), smallCaps: true })] }),
    new Table({ width: { size: total, type: WidthType.DXA }, columnWidths: widths, rows,
      alignment: AlignmentType.CENTER }),
    ...(spec.note ? [new Paragraph({ spacing: { before: 30, after: 100 },
      children: runs(spec.note, { size: PT(7), italics: false }) })] : [new Paragraph({ spacing: { after: 80 }, children: [] })]),
  ];
}

// --- figures -------------------------------------------------------------------------------
function figure(spec) {
  const file = path.join(figDir, spec.file);
  const buf = fs.readFileSync(file);
  const w = buf.readUInt32BE(16), h = buf.readUInt32BE(20);          // PNG header
  const widthPx = 336;                                             // 3.5 in at 96 dpi
  figNo += 1;
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 100, after: 40 }, keepNext: true,
      children: [new ImageRun({ type: "png", data: buf,
        transformation: { width: widthPx, height: Math.round(widthPx * h / w) },
        altText: { title: spec.caption, description: spec.caption, name: spec.file } })] }),
    new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 120 },
      children: runs(`Fig. ${figNo}. ${spec.caption}`, { size: PT(8) }) }),
  ];
}

const TABLES = Object.assign(require("./static_tables.js"), D.tables);
const FIGURES = D.figures;

function section(i, sec) {
  const out = [heading(i, sec.title)];
  for (const p of sec.paras) {
    if (typeof p === "string") out.push(body(p));
    else if (p.sub) out.push(subheading(p.sub));
    else if (p.bullets) p.bullets.forEach((b) => out.push(bullet(b)));
    else if (p.table) out.push(...table(TABLES[p.table]));
    else if (p.figure) out.push(...figure(FIGURES[p.figure]));
  }
  return out;
}

// --- front matter -------------------------------------------------------------------------
const title = new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 160 },
  children: [new TextRun({ text: D.title, font: FONT, size: PT(22) })] });
const authorCell = (lines) => new TableCell({
  width: { size: 5100, type: WidthType.DXA },
  borders: { top: none, bottom: none, left: none, right: none },
  children: lines.map((l, i) => new Paragraph({ alignment: AlignmentType.CENTER,
    children: [new TextRun({ text: l, font: FONT, size: PT(i === 0 ? 11 : 9), italics: i === 1 })] })),
});
const authors = new Table({
  width: { size: 10200, type: WidthType.DXA }, columnWidths: [5100, 5100], alignment: AlignmentType.CENTER,
  rows: [new TableRow({ children: D.authors.map(authorCell) })],
});
const abstract = new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 80, line: 220 },
  children: [new TextRun({ text: "Abstract", font: FONT, size: PT(9), bold: true, italics: true }),
    new TextRun({ text: "—" + D.abstract, font: FONT, size: PT(9), bold: true })] });
const keywords = new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { after: 120 },
  children: [new TextRun({ text: "Index Terms", font: FONT, size: PT(9), bold: true, italics: true }),
    new TextRun({ text: "—" + D.keywords, font: FONT, size: PT(9), bold: true })] });

const sections = [S.intro, S.related, S.system, S.method, D.results, D.discussion, D.conclusion];
const main = [abstract, keywords];
sections.forEach((s, i) => main.push(...section(i, s)));

// references
main.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 160, after: 80 },
  children: [new TextRun({ text: "References", font: FONT, size: PT(10), smallCaps: true })] }));
D.references.forEach((r, i) => main.push(new Paragraph({
  alignment: AlignmentType.JUSTIFIED, spacing: { after: 30 }, indent: { left: 360, hanging: 360 },
  children: [new TextRun({ text: `[${i + 1}]\t`, font: FONT, size: PT(8) }), ...runs(r, { size: PT(8) })],
  tabStops: [{ type: "left", position: 360 }],
})));

const page = { size: { width: 12240, height: 15840 },
  margin: { top: 1080, bottom: 1440, left: 1015, right: 1015 } };
const doc = new Document({
  creator: D.authors.map((a) => a[0]).join(", "), title: D.title,
  styles: { default: { document: { run: { font: FONT, size: PT(10) } } } },
  numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•",
    alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 360, hanging: 200 } } } }] }] },
  sections: [
    { properties: { page }, children: [title, authors, new Paragraph({ spacing: { after: 120 }, children: [] })] },
    { properties: { page, type: SectionType.CONTINUOUS, column: { count: 2, space: 360, equalWidth: true } },
      children: main },
  ],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(outPath, b); console.log("wrote", outPath); });
