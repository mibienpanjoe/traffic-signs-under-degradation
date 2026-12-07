import csv

from signs.detection import compare


def _csv(path, rows):
    fields = ["degradation", "severity", "classifier", "ap_any_sign", "named_share"]
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_comparison_averages_severities_per_classifier(tmp_path):
    rows = [
        ("clean", 0, "a", 0.9, 0.8),
        ("haze", 1, "a", 0.6, 0.5),
        ("haze", 5, "a", 0.2, 0.1),
        ("clean", 0, "b", 0.9, 0.7),
        ("haze", 1, "b", 0.6, 0.6),
    ]
    keys = ["degradation", "severity", "classifier", "ap_any_sign", "named_share"]
    _csv(tmp_path / "r.csv", [dict(zip(keys, r, strict=True)) for r in rows])
    systems = {
        "A": compare.load(tmp_path / "r.csv", "a"),
        "B": compare.load(tmp_path / "r.csv", "b"),
    }
    named = compare.table(systems, "named_share")
    assert named["A"]["clean"] == 0.8
    assert abs(named["A"]["haze"] - 0.3) < 1e-9
    assert abs(named["A"]["mean degraded"] - 0.3) < 1e-9
    assert named["B"]["haze"] == 0.6
    compare.write(systems, tmp_path / "out")
    text = (tmp_path / "out" / "comparison.md").read_text()
    assert "| A | 80.0 | 30.0 | 30.0 |" in text
    assert (tmp_path / "out" / "comparison.png").is_file()
