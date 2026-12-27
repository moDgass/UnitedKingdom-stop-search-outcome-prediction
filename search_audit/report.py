"""Build the standalone, offline HTML explorer from aggregate results."""
import json
from pathlib import Path


def render(result, path):
    template = Path(__file__).with_name("explorer.html").read_text(encoding="utf8")
    boundaries = json.loads(Path(__file__).with_name("boundaries.json").read_text())
    report = dict(result, boundaries=boundaries)
    replay = Path(__file__).resolve().parents[1] / "reports" / "rolling" / "replay.json"
    if replay.exists() and result.get("extension"):
        study = json.loads(replay.read_text(encoding="utf8"))
        if study["reference_fingerprint"] == result["fingerprint"]:
            report["rolling"] = study
    payload = json.dumps(report,ensure_ascii=True,allow_nan=False,separators=(",",":"))
    path.write_text(template.replace("__AUDIT_DATA__",payload.replace("<",r"\u003c")),encoding="utf8")

