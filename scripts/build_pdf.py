#!/usr/bin/env python3
"""
Compile Complement_Convertase_Translational_Atlas_Preprint.md to publication-grade PDF
using Google Chrome headless with academic CSS typography, running headers/footers,
hyphens: none on code, and embedded high-DPI PNG figures.
"""

from __future__ import annotations

import base64
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
MD_PATH = ROOT / "Complement_Convertase_Translational_Atlas_Preprint.md"
PDF_PATH = ROOT / "Complement_Convertase_Translational_Atlas_Preprint.pdf"

CHROME_CANDIDATES = [
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Chromium.app/Contents/MacOS/Chromium",
    "google-chrome",
    "chromium",
    "chromium-browser",
]


def find_chrome() -> str:
    for cand in CHROME_CANDIDATES:
        if Path(cand).exists():
            return cand
        found = shutil.which(cand)
        if found:
            return found
    raise RuntimeError("Google Chrome / Chromium binary not found for headless PDF rendering.")


def embed_local_images_as_data_uris(html_body: str, base_dir: Path) -> str:
    def repl(match: re.Match[str]) -> str:
        pre, src, post = match.group(1), match.group(2), match.group(3)
        if src.startswith(("http://", "https://", "data:")):
            return match.group(0)
        img_path = (base_dir / src).resolve()
        if not img_path.exists():
            raise FileNotFoundError(f"Embedded figure not found: {img_path}")
        b64 = base64.b64encode(img_path.read_bytes()).decode("ascii")
        ext = img_path.suffix.lstrip(".").lower() or "png"
        return f'{pre}data:image/{ext};base64,{b64}{post}'

    return re.sub(r'(<img[^>]+src=")([^"]+)("[^>]*>)', repl, html_body)


def wrap_figures_cleanly(html_body: str) -> str:
    # Wrap standalone figure image + immediately following **Figure N.** caption together so they NEVER split!
    html_body = re.sub(
        r"<p>(<img[^>]+>)</p>\s*<p>(<strong>Figure \d+\..*?)</p>",
        r'<div class="figure-block">\1<p class="figure-caption">\2</p></div>',
        html_body,
        flags=re.DOTALL,
    )
    # Fallback for any standalone image without following caption
    html_body = re.sub(
        r"<p>(<img[^>]+>)</p>",
        r'<div class="figure-block">\1</div>',
        html_body,
    )
    # Tag standalone **Table N.** caption paragraphs so CSS keeps them attached to the following table
    html_body = re.sub(
        r"<p>(<strong>Table \d+\..*?)</p>",
        r'<p class="table-caption">\1</p>',
        html_body,
        flags=re.DOTALL,
    )
    # Tag References <ol> so individual citations never split a 1-line DOI across page breaks
    html_body = re.sub(
        r"(<h2>7\. References</h2>\s*)<ol>",
        r'\1<ol class="references">',
        html_body,
    )
    return html_body


CSS = """
@page {
  size: letter;
  margin: 0.62in 0.58in 0.66in 0.58in;
  @top-left {
    content: "Complement Convertase Translational Atlas (2026)";
    font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
    font-size: 7.4pt;
    color: #555555;
  }
  @top-right {
    content: "Bailey, J. M. (ORCID: 0009-0000-6433-5772)";
    font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
    font-size: 7.4pt;
    color: #555555;
  }
  @bottom-center {
    content: "Page " counter(page) " of " counter(pages);
    font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
    font-size: 7.8pt;
    color: #444444;
  }
}

@page :first {
  @top-left { content: ""; }
  @top-center { content: ""; }
  @top-right { content: ""; }
}

* {
  box-sizing: border-box;
}

body {
  font-family: "Georgia", "Times New Roman", serif;
  font-size: 9.1pt;
  line-height: 1.41;
  color: #1a1a1a;
  margin: 0;
  padding: 0;
  text-align: left;
  hyphens: auto;
}

h1 {
  font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
  font-size: 16.0pt;
  line-height: 1.24;
  font-weight: 700;
  color: #0d2b45;
  margin: 0 0 8pt 0;
  padding-bottom: 6pt;
  border-bottom: 2px solid #1b5e8a;
  hyphens: none;
  break-after: avoid;
}

h2 {
  font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
  font-size: 11.8pt;
  font-weight: 700;
  color: #0d2b45;
  margin: 14pt 0 5pt 0;
  padding-bottom: 2pt;
  border-bottom: 0.75pt solid #c8d6e5;
  hyphens: none;
  break-after: avoid;
}

h3 {
  font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
  font-size: 10.2pt;
  font-weight: 700;
  color: #1b4965;
  margin: 10pt 0 4pt 0;
  hyphens: none;
  break-after: avoid;
}

h4 {
  font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
  font-size: 9.4pt;
  font-weight: 700;
  color: #2c3e50;
  margin: 8pt 0 3pt 0;
  hyphens: none;
  break-after: avoid;
}

p {
  margin: 0 0 6.5pt 0;
  orphans: 3;
  widows: 3;
}

ul, ol {
  margin: 3pt 0 7pt 0;
  padding-left: 16pt;
}

li {
  margin-bottom: 3pt;
  orphans: 2;
  widows: 2;
}

ol.references li {
  break-inside: avoid;
  page-break-inside: avoid;
}

hr {
  border: none;
  border-top: 0.8pt solid #d0d7de;
  margin: 8pt 0 10pt 0;
}

code {
  font-family: "SFMono-Regular", Menlo, Consolas, monospace;
  font-size: 8.1pt;
  background-color: #f3f6f9;
  padding: 0.5pt 2.5pt;
  border-radius: 2pt;
  color: #163a5f;
  hyphens: none;
  white-space: nowrap;
}

a {
  color: #1b5e8a;
  text-decoration: none;
  hyphens: none;
  -webkit-hyphens: none;
  overflow-wrap: anywhere;
  word-break: normal;
}

.table-caption {
  font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
  font-size: 8.1pt;
  line-height: 1.34;
  color: #0d2b45;
  margin: 9pt 0 3pt 0;
  hyphens: none;
  break-after: avoid;
  page-break-after: avoid;
}

.figure-caption {
  font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
  font-size: 7.9pt;
  line-height: 1.35;
  color: #2c3e50;
  text-align: left;
  margin: 4pt 0 0 0;
  hyphens: none;
}

table {
  width: 100%;
  border-collapse: collapse;
  margin: 7pt 0 10pt 0;
  font-family: "Helvetica Neue", Helvetica, Arial, sans-serif;
  font-size: 7.2pt;
  line-height: 1.32;
  hyphens: none;
  table-layout: auto;
}

thead {
  display: table-header-group;
}

tr {
  break-inside: avoid;
}

th {
  background-color: #0d2b45;
  color: #ffffff;
  font-weight: 600;
  text-align: left;
  padding: 4pt 4.5pt;
  border: 0.5pt solid #0d2b45;
}

td {
  padding: 3.5pt 4.5pt;
  border: 0.5pt solid #cfd8dc;
  vertical-align: top;
}

tbody tr:nth-child(even) {
  background-color: #f7fafc;
}

td code {
  font-size: 6.9pt;
  padding: 0.2pt 1.5pt;
  white-space: normal;
  hyphens: none;
}

th code {
  font-size: 6.9pt;
  padding: 0.3pt 2pt;
  background-color: rgba(255, 255, 255, 0.16);
  color: #ffffff;
  white-space: normal;
  hyphens: none;
}

.figure-block {
  margin: 7pt 0 9pt 0;
  text-align: center;
  break-inside: avoid;
  page-break-inside: avoid;
}

.figure-block img {
  max-width: 100%;
  max-height: 5.55in;
  height: auto;
  border: 0.5pt solid #d8dee4;
  border-radius: 2pt;
  padding: 2pt;
  background: #ffffff;
}

sup, sub {
  font-size: 72%;
  line-height: 0;
}
"""


def build_pdf() -> None:
    md_text = MD_PATH.read_text(encoding="utf-8")
    html_body = markdown.markdown(
        md_text,
        extensions=["tables", "fenced_code", "sane_lists", "smarty"],
        extension_configs={"smarty": {"smart_dashes": False}},
    )
    html_body = embed_local_images_as_data_uris(html_body, ROOT)
    html_body = wrap_figures_cleanly(html_body)

    full_html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Complement Convertase Translational Atlas (2026)</title>
  <style>{CSS}</style>
</head>
<body>
{html_body}
</body>
</html>
"""
    chrome_bin = find_chrome()
    with tempfile.TemporaryDirectory() as tmpdir:
        html_file = Path(tmpdir) / "preprint.html"
        html_file.write_text(full_html, encoding="utf-8")
        cmd = [
            chrome_bin,
            "--headless=new",
            "--disable-gpu",
            "--no-sandbox",
            "--print-to-pdf-no-header",
            f"--print-to-pdf={PDF_PATH}",
            html_file.as_uri(),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if res.returncode != 0 or not PDF_PATH.exists():
            raise RuntimeError(f"Chrome headless PDF build failed (rc={res.returncode}): {res.stderr}")
    print(f"[PDF] Built {PDF_PATH.name} ({PDF_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    build_pdf()
