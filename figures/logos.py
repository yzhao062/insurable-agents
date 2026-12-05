"""Model-family marks for Figures 3 and E3.

The paper's figures draw the monochrome icons of LobeHub Icons (MIT), taken from
https://github.com/lobehub/lobe-icons/tree/55746b0b082258211121c70bd26e6878fd3bd292/packages/static-svg/icons
and saved as figures/logos/<family>.svg. This repository does not include them; without that folder the figures are
drawn with model names only. Each icon uses a 24-unit viewBox and is drawn in ink on a white rounded badge.
"""
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

from matplotlib.offsetbox import AnnotationBbox, DrawingArea
from matplotlib.patches import FancyBboxPatch, PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.transforms import Affine2D

HERE = Path(__file__).resolve().parent / "logos"
FAMILY = {
    "Qwen2.5-14B": "qwen", "Qwen3-14B": "qwen", "Qwen3.5-9B": "qwen", "Qwen3.5-27B": "qwen", "Qwen3.5-122B": "qwen",
    "Qwen3 235B": "qwen", "Mistral 2501": "mistral", "Mistral 2506": "mistral", "Mistral Large 3": "mistral",
    "MiniMax M2": "minimax", "MiniMax M2.1": "minimax", "MiniMax M2.5": "minimax", "gpt-oss-20b": "openai",
    "gpt-oss-120b": "openai", "Llama 4 Maverick": "meta",
    "Nova Lite": "nova", "Nova 2 Lite": "nova", "Sonnet 5": "claude", "Sonnet 5.5": "claude",
}


@lru_cache(maxsize=None)
def mark(family):
    from fontTools.pens.recordingPen import RecordingPen
    from fontTools.svgLib.path import parse_path

    pen = RecordingPen()
    for shape in ET.parse(HERE / f"{family}.svg").getroot().iter("{http://www.w3.org/2000/svg}path"):
        parse_path(shape.attrib["d"], pen)
    vertices, codes = [], []
    commands = {"moveTo": MplPath.MOVETO, "lineTo": MplPath.LINETO, "curveTo": MplPath.CURVE4, "qCurveTo": MplPath.CURVE3}
    for operation, points in pen.value:
        if operation == "closePath":
            vertices.append((0, 0))
            codes.append(MplPath.CLOSEPOLY)
        elif operation != "endPath":
            vertices.extend(points)
            codes.extend([commands[operation]] * len(points))
    return MplPath(vertices, codes)


def badge(ax, xy, model, size=8.0, ink="#202923", xycoords="data", box_alignment=(0.5, 0.5), offset=(0, 0)):
    """Draw the family mark of `model` at `xy` as a square badge `size` points wide, or no-op if logos/ is absent."""
    family = FAMILY.get(model)
    if not family or not (HERE / f"{family}.svg").exists():
        return None
    area = DrawingArea(size, size)
    area.add_artist(FancyBboxPatch((0, 0), size, size, boxstyle="round,pad=0,rounding_size=1.6",
                                   facecolor="white", edgecolor="#DCE6DF", lw=0.4))
    scale = 0.78 * size / 24
    path = Affine2D().scale(scale, -scale).translate(0.11 * size, 0.89 * size).transform_path(mark(FAMILY[model]))
    area.add_artist(PathPatch(path, facecolor=ink, edgecolor="none"))
    ab = AnnotationBbox(area, xy, xycoords=xycoords, xybox=offset, boxcoords="offset points",
                        box_alignment=box_alignment, frameon=False, pad=0, annotation_clip=False)
    ax.add_artist(ab)
    return ab
