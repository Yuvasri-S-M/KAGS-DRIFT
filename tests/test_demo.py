import os
import tempfile

from kags_drift.demo import LocalBackend, build_console_html, export_dashboard_json, make_bank, replay, summarize
from kags_drift.engine import DriftEngine
from test_engine import small_artifact


def test_replay_summary_and_console_export():
    sessions, clients = make_bank(30, seed=5)
    backend = LocalBackend(DriftEngine(small_artifact()))
    res = replay(sessions, clients, backend, verbose=False)
    s = summarize(res)
    assert s["customers"] == 30 and s["attacks"] + s["genuine_customers"] == 30
    assert s["caught_before_cashout"] + s["alerted_too_late"] + s["missed"] + s["warned_before_attack_start"] \
        + s["alerted_long_before_attack"] == s["attacks"]
    assert len(res["days"]) > 100
    d = tempfile.mkdtemp()
    js = os.path.join(d, "bank.json")
    payload = export_dashboard_json(res, s, js)
    assert payload["horizon"] > 100 and payload["clients"]
    html = build_console_html(js, os.path.join(d, "console.html"))
    text = open(html).read()
    assert "JSON.parse" in text and "__DATA__" not in text
