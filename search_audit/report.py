"""Build the standalone, offline HTML explorer from aggregate results."""
import json
from pathlib import Path


def peer_comparisons(rows):
    """Pool other reportable forces in the same month. Bound missing outcomes separately."""
    from collections import defaultdict

    groups = defaultdict(dict)
    for row in rows:
        if row.get("n", 0) < 100 or row.get("observed") is None:
            continue
        n, missing = row["n"], row["missing"]
        if missing < 0 or n + missing != row["rows"] or not 0 <= row["observed"] <= 1:
            raise ValueError("Invalid outcome counts")
        group = groups[row["month"]]
        if row["force"] in group:
            raise ValueError("Duplicate monthly force")
        group[row["force"]] = (round(row["observed"] * n), n, missing)
    output = {}
    for month, group in groups.items():
        if len(group) < 2:
            continue
        actions, known, unknown = map(sum, zip(*group.values()))
        for force, (a, n, u) in group.items():
            b, m, v = actions - a, known - n, unknown - u
            lo, hi = a / (n + u), (a + u) / (n + u)
            other_lo, other_hi = b / (m + v), (b + v) / (m + v)
            output[f"{force}:{month}"] = dict(
                peers=len(group) - 1, known=m, rate=b / m, gap=a / n - b / m,
                own=[lo, hi], rest=[other_lo, other_hi], bounds=[lo - other_hi, hi - other_lo],
            )
    return output


def render(result, path):
    template = Path(__file__).with_name("explorer.html").read_text(encoding="utf8")
    boundaries = json.loads(Path(__file__).with_name("boundaries.json").read_text())
    report = dict(result, boundaries=boundaries, peers=peer_comparisons(result["monthly"]))
    replay = Path(__file__).resolve().parents[1] / "reports" / "rolling" / "replay.json"
    if replay.exists() and result.get("extension"):
        study = json.loads(replay.read_text(encoding="utf8"))
        if study["reference_fingerprint"] == result["fingerprint"]:
            report["rolling"] = study
    payload = json.dumps(report,ensure_ascii=True,allow_nan=False,separators=(",",":"))
    path.write_text(template.replace("__AUDIT_DATA__",payload.replace("<",r"\u003c")),encoding="utf8")

