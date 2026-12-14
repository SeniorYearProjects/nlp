import argparse
import os
import subprocess
import tempfile

import markdown

CSS = """
@page { size: A4; margin: 16mm 14mm; }
body { font-family: "Noto Sans", "Noto Sans Arabic", sans-serif; font-size: 9.5pt; line-height: 1.4; }
h1 { font-size: 17pt; } h3 { font-size: 11pt; }
h2 { font-size: 13.5pt; margin-top: 16pt; border-bottom: 1px solid #ccc; padding-bottom: 2pt; }
table { border-collapse: collapse; margin: 6pt 0; font-size: 8pt; width: 100%; }
tr { page-break-inside: avoid; }
th, td { border: 1px solid #bbb; padding: 2pt 5pt; vertical-align: top; }
th { background: #eee; }
code { font-size: 8.5pt; background: #f4f4f4; padding: 0 2pt; }
pre { background: #f4f4f4; padding: 6pt; font-size: 8.5pt; white-space: pre-wrap; }
img { max-width: 100%; display: block; margin: 6pt auto; page-break-inside: avoid; }
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Render a Markdown report to PDF with headless Chrome.")
    parser.add_argument("source", nargs="?", default="report.md")
    parser.add_argument("--out")
    parser.add_argument("--chrome", default="google-chrome-stable")
    args = parser.parse_args()

    out = os.path.abspath(args.out or os.path.splitext(args.source)[0] + ".pdf")
    with open(args.source, encoding="utf-8") as fh:
        body = markdown.markdown(fh.read(), extensions=["tables", "fenced_code"])
    # relative image paths resolve against the HTML file, so it is written next to the source
    base = os.path.dirname(os.path.abspath(args.source))
    with tempfile.NamedTemporaryFile("w", suffix=".html", dir=base, delete=False, encoding="utf-8") as fh:
        fh.write(f"<!doctype html><html><head><meta charset='utf-8'><style>{CSS}</style></head>"
                 f"<body>{body}</body></html>")
        html = fh.name
    try:
        subprocess.run([args.chrome, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={out}", f"file://{html}"], check=True, capture_output=True)
    finally:
        os.remove(html)
    print(out)


if __name__ == "__main__":
    main()
