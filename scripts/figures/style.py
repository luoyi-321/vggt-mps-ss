"""Shared colours and matplotlib settings for the paper figures.

One meaning per colour across all figures:
  REF   (orange) -- anything that involves VGGT's reference frame 0
  NOREF (grey)   -- the same configuration without frame 0
  SHARED (blue)  -- evenly spaced shared key set
  DPP   (teal)   -- DPP (BlazeVGGT-style) shared key set
  PERQ  (purple) -- per-query graphs
  DENSE (black)  -- dense VGGT
"""

import matplotlib as mpl

REF = "#D9781F"
NOREF = "#9AA3AD"
SHARED = "#1F5F8B"
DPP = "#2A9D8F"
PERQ = "#7B5EA7"
DENSE = "#222222"
OMIT = "#EEF1F4"
GT = "#555555"


def apply() -> None:
    mpl.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.titlesize": 9,
        "axes.labelsize": 8,
        "legend.fontsize": 7.5,
        "xtick.labelsize": 7.5,
        "ytick.labelsize": 7.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def save(fig, out_dir, name: str) -> None:
    from pathlib import Path

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.pdf")
    fig.savefig(out_dir / f"{name}.png", dpi=300)
    print(f"wrote {out_dir / name}.pdf/.png")
