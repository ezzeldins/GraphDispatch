// Shared helpers for the Word report: styles, paragraphs, tables, figures.
const fs = require("fs");
const path = require("path");
const {
  Paragraph, TextRun, HeadingLevel, Table, TableRow, TableCell, WidthType, AlignmentType,
  ShadingType, BorderStyle, ImageRun, LevelFormat,
} = require("docx");

const ROOT = path.resolve(__dirname, "..");
const FONT = "Calibri";
const ACCENT = "1F4E79";
const PAGE_W = 11906, MARGIN = 1300; // A4, ~0.9in margins
const CONTENT_W = PAGE_W - 2 * MARGIN;

const styles = {
  default: { document: { run: { font: FONT, size: 22 }, paragraph: { spacing: { after: 120, line: 276 } } } },
  paragraphStyles: [
    { id: "Title", name: "Title", basedOn: "Normal", run: { font: FONT, size: 44, bold: true, color: ACCENT },
      paragraph: { spacing: { before: 0, after: 200 }, keepNext: true } },
    { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
      run: { font: FONT, size: 30, bold: true, color: ACCENT },
      paragraph: { spacing: { before: 320, after: 140 }, keepNext: true, outlineLevel: 0 } },
    { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
      run: { font: FONT, size: 25, bold: true, color: "2E2E2E" },
      paragraph: { spacing: { before: 220, after: 100 }, keepNext: true, outlineLevel: 1 } },
    { id: "Caption", name: "Caption", basedOn: "Normal", run: { font: FONT, size: 19, italics: true, color: "444444" },
      paragraph: { spacing: { before: 60, after: 200 } } },
  ],
};

const numbering = {
  config: [
    { reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "\u2022", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 540, hanging: 270 } } } }] },
    { reference: "numbers", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT,
      style: { paragraph: { indent: { left: 540, hanging: 300 } } } }] },
  ],
};

const { cite } = require("./refs");

// Inline markup: **bold**, *italic*, `code`; {key1,key2} -> [n1, n2] citations.
function runs(text, base = {}) {
  text = cite(text);
  const out = [];
  const re = /(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)/g;
  let last = 0, m;
  while ((m = re.exec(text))) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    if (t.startsWith("**")) out.push(new TextRun({ text: t.slice(2, -2), bold: true, ...base }));
    else if (t.startsWith("`")) out.push(new TextRun({ text: t.slice(1, -1), font: "Consolas", size: 20, ...base }));
    else out.push(new TextRun({ text: t.slice(1, -1), italics: true, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}

const P = (text, opts = {}) => new Paragraph({ children: runs(text), alignment: AlignmentType.JUSTIFIED, ...opts });
const H1 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(text)] });
const H2 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(text)] });
const bullet = (text) => new Paragraph({ numbering: { reference: "bullets", level: 0 }, children: runs(text),
  spacing: { after: 60 } });
const numbered = (text) => new Paragraph({ numbering: { reference: "numbers", level: 0 }, children: runs(text),
  spacing: { after: 60 } });
const caption = (text) => new Paragraph({ style: "Caption", children: runs(text), alignment: AlignmentType.CENTER });
const code = (lines) => lines.map((l) => new Paragraph({
  children: [new TextRun({ text: l || " ", font: "Consolas", size: 18 })],
  spacing: { after: 0, line: 240 }, shading: { type: ShadingType.CLEAR, fill: "F3F4F6" },
  indent: { left: 200 },
}));

const border = { style: BorderStyle.SINGLE, size: 4, color: "BFBFBF" };
const borders = { top: border, bottom: border, left: border, right: border };

// rows: array of arrays of strings; first row is the header. widths in DXA summing to CONTENT_W (scaled if not).
function table(rows, widths, { highlightRows = [], fontSize = 18 } = {}) {
  const total = widths.reduce((a, b) => a + b, 0);
  const w = widths.map((x) => Math.round((x * CONTENT_W) / total));
  w[w.length - 1] += CONTENT_W - w.reduce((a, b) => a + b, 0);
  return new Table({
    width: { size: CONTENT_W, type: WidthType.DXA },
    columnWidths: w,
    rows: rows.map((r, ri) => new TableRow({
      tableHeader: ri === 0,
      children: r.map((cell, ci) => new TableCell({
        borders,
        width: { size: w[ci], type: WidthType.DXA },
        shading: ri === 0 ? { fill: "DCE6F1", type: ShadingType.CLEAR, color: "auto" }
          : highlightRows.includes(ri) ? { fill: "EEF5FC", type: ShadingType.CLEAR, color: "auto" } : undefined,
        margins: { top: 50, bottom: 50, left: 90, right: 90 },
        children: [new Paragraph({ spacing: { after: 0 }, alignment: ci === 0 ? AlignmentType.LEFT : AlignmentType.CENTER,
          children: runs(String(cell), { size: fontSize, bold: ri === 0 || highlightRows.includes(ri) ? true : undefined }) })],
      })),
    })),
  });
}

// PNG size from its header, to keep the aspect ratio.
function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}

function figure(rel, widthPx, text) {
  const file = path.join(ROOT, rel);
  if (!fs.existsSync(file)) return [P(`[missing figure ${rel}]`)];
  const { w, h } = pngSize(file);
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 120, after: 0 },
      children: [new ImageRun({ type: "png", data: fs.readFileSync(file),
        transformation: { width: widthPx, height: Math.round((widthPx * h) / w) },
        altText: { title: rel, description: text, name: path.basename(rel) } })] }),
    caption(text),
  ];
}

module.exports = { ROOT, FONT, ACCENT, CONTENT_W, PAGE_W, MARGIN, styles, numbering, runs, P, H1, H2, bullet,
  numbered, caption, code, table, figure };
