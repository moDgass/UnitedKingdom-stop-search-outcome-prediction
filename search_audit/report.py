"""Build the standalone, offline HTML explorer from aggregate results."""
import json
from pathlib import Path


def render(result, path):
    template = Path(__file__).with_name("explorer.html").read_text(encoding="utf8")
    boundaries = json.loads(Path(__file__).with_name("boundaries.json").read_text())
    payload = json.dumps(dict(result,boundaries=boundaries),ensure_ascii=True,allow_nan=False,separators=(",",":"))
    path.write_text(template.replace("__AUDIT_DATA__",payload.replace("<",r"\u003c")),encoding="utf8")

