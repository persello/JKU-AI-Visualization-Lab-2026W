"""Static test images against onboard video: the confidence of every detection, for the slides.

Redraws the Phase I AI-aided box plot (`phase1/ai-aided/plot_video_behavior.py`, Plotly) in the
look of the other slide figures, so its text stays readable on a slide. Same data, same
statistic: the detections in `phase1/ai-aided/predictions.csv` (962 static test images) and
`phase1/ai-aided/video_predictions.csv` (onboard video frames), both kept from confidence 0.1.

From the repository root:

    uv run python slides/figures/static_vs_video.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "phase1" / "human-only"))
import size_analysis

DATA = ROOT / "phase1" / "ai-aided"
OUT = Path(__file__).resolve().parent
STATIC, VIDEO = size_analysis.MUTED, size_analysis.OUTCOME_COLOURS[3]  # grey baseline, red


def main() -> None:
    static = pd.read_csv(DATA / "predictions.csv", usecols=["confidence"])["confidence"]
    video = pd.read_csv(DATA / "video_predictions.csv", usecols=["confidence"])["confidence"]

    size_analysis.style()
    fig, ax = plt.subplots(figsize=size_analysis.FIGSIZE)
    rows = [(video, VIDEO, "Onboard video frames"), (static, STATIC, "Static test images")]
    for y, (conf, colour, _) in enumerate(rows):
        ax.boxplot(
            conf,
            positions=[y],
            orientation="horizontal",
            widths=0.5,
            whis=(0, 100),
            patch_artist=True,
            boxprops={"facecolor": colour, "alpha": 0.25, "edgecolor": colour, "linewidth": 2},
            medianprops={"color": colour, "linewidth": 3},
            whiskerprops={"color": colour, "linewidth": 2},
            capprops={"color": colour, "linewidth": 2},
            showfliers=False,
        )
        med = conf.median()
        ax.annotate(
            f"median {med:.2f}",
            (med, y + 0.25),
            xytext=(0, 6),
            textcoords="offset points",
            ha="center",
            va="bottom",
            color=size_analysis.INK,
        )

    ax.set_yticks(
        range(len(rows)),
        [f"{label}\n{len(conf):,} detections" for conf, _, label in rows],
    )
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="y", visible=False)
    ax.set_ylim(-0.6, len(rows) - 0.25)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Confidence of each detection (box: middle half; whiskers: full range from 0.1)")
    fig.tight_layout()
    size_analysis.save(fig, OUT, "static_vs_video")
    print(f"static median {static.median():.3f}, video median {video.median():.3f}")


if __name__ == "__main__":
    main()
