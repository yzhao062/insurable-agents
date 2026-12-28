"""Render README figures with PyMuPDF. Run python reproduce.py first for Figure 3."""

from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
SOURCES = {
    "overview": (HERE / "overview.pdf", 144),
    "refund": (HERE / "refund.pdf", 144),
    "testbed": (HERE.parent / "figures" / "out" / "testbed.pdf", 220),
}

for name, (pdf, dpi) in SOURCES.items():
    with pymupdf.open(pdf) as doc:
        doc[0].get_pixmap(dpi=dpi).save(HERE / f"{name}.png")
    print(f"wrote assets/{name}.png")
