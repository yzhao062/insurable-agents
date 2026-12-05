"""Render the README images from their PDF sources: python assets/make_assets.py (needs pymupdf).

overview.pdf is Figure 1 of the paper. testbed.png is Figure 3, rendered from figures/out/testbed.pdf, which
python reproduce.py writes. Both PNGs are rendered at 220 dpi.
"""
from pathlib import Path

import pymupdf

HERE = Path(__file__).resolve().parent
SOURCES = {"overview": HERE / "overview.pdf", "testbed": HERE.parent / "figures" / "out" / "testbed.pdf"}

for name, pdf in SOURCES.items():
    page = pymupdf.open(pdf)[0]
    page.get_pixmap(dpi=220).save(HERE / f"{name}.png")
    print(f"wrote assets/{name}.png")
