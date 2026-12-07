"""Phase 7 against Phase 9: the same damaged test photos, three detectors.

Reads the CSVs `signs detect-degraded` and `signs detector-degraded`
wrote and lines them up: share of test signs named right and AP for any
sign, per degradation and severity, plus the mean over severities.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from signs.data.degradations import DEGRADATIONS


def load(path: Path, classifier: str) -> dict[tuple[str, int], dict]:
    with open(path, newline="") as handle:
        rows = [r for r in csv.DictReader(handle) if r["classifier"] == classifier]
    return {(r["degradation"], int(r["severity"])): r for r in rows}


def table(systems: dict[str, dict], key: str) -> dict[str, dict[str, float]]:
    """{system: {"clean": v, degradation: mean over severities, "mean degraded": v}}."""
    out = {}
    for label, rows in systems.items():
        row = {"clean": float(rows[("clean", 0)][key])}
        for name in DEGRADATIONS:
            values = [float(r[key]) for (d, s), r in rows.items() if d == name]
            if values:
                row[name] = float(np.mean(values))
        row["mean degraded"] = float(np.mean([v for k, v in row.items() if k != "clean"]))
        out[label] = row
    return out


def markdown(named: dict, ap: dict) -> str:
    columns = ["clean", *[n for n in DEGRADATIONS if n in next(iter(named.values()))]]
    columns.append("mean degraded")
    titles = [DEGRADATIONS[c].title if c in DEGRADATIONS else c.capitalize() for c in columns]
    lines = [
        "# Detectors on damaged GTSDB test photos",
        "",
        "Share of the 361 test signs named right (box kept at the cut chosen on clean "
        "validation photos, class right), in percent; damaged columns average "
        "severities 1, 3 and 5.",
        "",
        "| Detector + classifier | " + " | ".join(titles) + " |",
        "|---|" + "---|" * len(columns),
    ]
    for label, row in named.items():
        lines.append(f"| {label} | " + " | ".join(f"{100 * row[c]:.1f}" for c in columns) + " |")
    lines += ["", "AP for any sign (box right, class ignored):", ""]
    lines += ["| Detector | " + " | ".join(titles) + " |", "|---|" + "---|" * len(columns)]
    for label, row in ap.items():
        lines.append(f"| {label} | " + " | ".join(f"{row[c]:.3f}" for c in columns) + " |")
    return "\n".join(lines) + "\n"


def figure(systems: dict[str, dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = [n for n in DEGRADATIONS if any(d == n for rows in systems.values() for d, _ in rows)]
    styles = ["-", "--", "-.", ":"]
    colours = ["#7f7f7f", "#1f77b4", "#d62728", "#2ca02c"]
    fig, axes = plt.subplots(2, 4, figsize=(14, 6.4), sharey=True)
    for axis, name in zip(axes.ravel(), names, strict=False):
        for (label, rows), style, colour in zip(systems.items(), styles, colours, strict=False):
            points = sorted((s, float(r["named_share"])) for (d, s), r in rows.items() if d == name)
            xs = [0] + [p[0] for p in points]
            ys = [float(rows[("clean", 0)]["named_share"])] + [p[1] for p in points]
            axis.plot(xs, ys, style, marker="o", markersize=3, color=colour, label=label)
        axis.set_title(DEGRADATIONS[name].title)
        axis.set_xticks(range(0, 6))
        axis.set_ylim(0, 1)
        axis.grid(alpha=0.3)
    for axis in axes[:, 0]:
        axis.set_ylabel("share of signs named right")
    for axis in axes[1]:
        axis.set_xlabel("severity")
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle("GTSDB test photos under damage: classical against learned detection")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write(systems: dict[str, dict], out: Path) -> None:
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    named, ap = table(systems, "named_share"), table(systems, "ap_any_sign")
    (out / "comparison.md").write_text(markdown(named, ap))
    figure(systems, out / "comparison.png")
