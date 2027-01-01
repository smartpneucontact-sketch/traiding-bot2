"""P_SWAP bookkeeping: the bundle a slot runs is recorded once per version.

protocol_process.json, P_SWAP: "The selection sha256 and bundle version
are logged in the slot's state/history at the swap." First needed at the
first live re-selection (2027-01-01, bundle combo_v2_process.2027.3cef1be7).

Run:  /opt/anaconda3/bin/python -m pytest tests/test_bundle_swap.py -v
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

os.environ.setdefault("DATA_DIR", os.environ.get("DATA_DIR") or tempfile.mkdtemp(prefix="combo_test_swap_"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import pytest

import core.runner as runner_mod
from core.protocol import BUNDLE_HISTORY_KEY, BUNDLE_HISTORY_MAX, note_bundle_version
from core.state import load_state, save_state

import test_auction_round10 as harness   # make_mc, _wire_runner, _panel, FakeModel

ROOT = Path(__file__).resolve().parent.parent
V2026 = "combo_v2_process.2026.eab69a50"
V2027 = "combo_v2_process.2027.3cef1be7"


def bundle(version=V2027, selection=True):
    b = {"version": version, "saved_at": "2027-01-01T23:30:57+00:00", "provenance": {}}
    if selection:
        b["provenance"]["selection"] = {
            "year": 2027, "cutoff": "2026-12-31",
            "picks": ["dual_momentum_vol", "xs_momentum_top30", "xs_momentum_12_1"],
            "file_sha256_8": "3cef1be7", "file_sha256": "3cef1be7" + "0" * 56,
            "seal_sha256": "e64ca686" + "1" * 56, "file": "x.json"}
    return b


def test_first_run_on_a_version_writes_one_row():
    state = {"history": [{"date": "2026-12-28"}]}
    row = note_bundle_version(state, bundle(), "2027-01-04")
    assert row == state[BUNDLE_HISTORY_KEY][0]
    assert row["date"] == "2027-01-04" and row["version"] == V2027 and row["previous"] is None
    assert row["selection"] == {"year": 2027, "cutoff": "2026-12-31",
                                "picks": ["dual_momentum_vol", "xs_momentum_top30", "xs_momentum_12_1"],
                                "file_sha256": "3cef1be7" + "0" * 56,
                                "seal_sha256": "e64ca686" + "1" * 56}
    assert state["history"] == [{"date": "2026-12-28"}]          # rebalance rows untouched
    # the same version again: nothing
    assert note_bundle_version(state, bundle(), "2027-01-05") is None
    assert len(state[BUNDLE_HISTORY_KEY]) == 1


def test_a_swap_names_the_version_it_replaced():
    state = {}
    note_bundle_version(state, bundle(V2026), "2026-12-28")
    row = note_bundle_version(state, bundle(V2027), "2027-01-04")
    assert row["previous"] == V2026 and row["version"] == V2027
    assert [r["version"] for r in state[BUNDLE_HISTORY_KEY]] == [V2026, V2027]
    # going back to an earlier bundle is a swap too
    back = note_bundle_version(state, bundle(V2026), "2027-01-05")
    assert back["previous"] == V2027 and len(state[BUNDLE_HISTORY_KEY]) == 3


def test_a_bundle_without_a_selection_records_version_only():
    state = {}
    row = note_bundle_version(state, bundle("v2.3_nofreeze", selection=False), "2027-01-04")
    assert row["version"] == "v2.3_nofreeze" and "selection" not in row
    # the 2026 bundle carried only the first 8 characters of the file hash
    old = bundle(V2026)
    del old["provenance"]["selection"]["file_sha256"], old["provenance"]["selection"]["seal_sha256"]
    row = note_bundle_version({}, old, "2026-07-27")
    assert row["selection"]["file_sha256"] == "3cef1be7" and row["selection"]["seal_sha256"] is None


@pytest.mark.parametrize("bad", [{}, {"version": None}, {"version": ""}, {"version": 7}, None, "x", []])
def test_no_version_no_row(bad):
    state = {}
    assert note_bundle_version(state, bad, "2027-01-04") is None and state == {}


def test_damaged_history_and_odd_inputs_never_raise():
    for hist in ("text", 5, None, {"a": 1}, [1, "x", None]):
        state = {BUNDLE_HISTORY_KEY: hist}
        row = note_bundle_version(state, bundle(), "2027-01-04")
        assert row["previous"] is None and state[BUNDLE_HISTORY_KEY] == [row]
    assert note_bundle_version(None, bundle(), "2027-01-04") is None       # no state to write to
    odd = bundle()
    odd["provenance"] = "not a dict"
    assert "selection" not in note_bundle_version({}, odd, "2027-01-04")
    odd["provenance"] = {"selection": ["list"]}
    assert "selection" not in note_bundle_version({}, odd, "2027-01-04")


def test_history_is_capped():
    state = {}
    for i in range(BUNDLE_HISTORY_MAX + 7):
        note_bundle_version(state, bundle(f"v{i}", selection=False), "2027-01-04")
    hist = state[BUNDLE_HISTORY_KEY]
    assert len(hist) == BUNDLE_HISTORY_MAX and hist[-1]["version"] == f"v{BUNDLE_HISTORY_MAX + 6}"
    assert hist[-1]["previous"] == f"v{BUNDLE_HISTORY_MAX + 5}"


def test_the_committed_process_bundle_records_its_selection():
    """The real 2027 bundle through the real loader."""
    b = runner_mod.load_model_bundle(ROOT / "model" / "combo_v2_process" / "model.pkl")
    row = note_bundle_version({}, b, "2027-01-04")
    assert row["version"] == V2027 and row["selection"]["year"] == 2027
    assert row["selection"]["file_sha256"].startswith("3cef1be7") and len(row["selection"]["file_sha256"]) == 64
    assert row["selection"]["seal_sha256"].startswith("e64ca686")
    assert row["selection"]["picks"] == ["dual_momentum_vol", "xs_momentum_top30", "xs_momentum_12_1"]
    for slot in ("combo_v2", "combo_v2_exp"):                 # the other slots record a version too
        other = runner_mod.load_model_bundle(ROOT / "model" / slot / "model.pkl")
        row = note_bundle_version({}, other, "2027-01-04")
        assert row["version"] == other["version"]
        assert "selection" not in row                         # no picks, no empty block


def test_a_selection_entry_without_picks_is_not_a_selection():
    """Candidate X's provenance has a `selection` entry of another kind;
    it must not leave a block of nulls in the row."""
    b = bundle("combo_v2_exp.1_asm_bst_btf1")
    b["provenance"]["selection"] = {"rule": "DECISION_RULE.md", "picks": []}
    assert "selection" not in note_bundle_version({}, b, "2027-01-04")
    b["provenance"]["selection"] = {"rule": "DECISION_RULE.md"}
    assert "selection" not in note_bundle_version({}, b, "2027-01-04")


def _wire(monkeypatch, version):
    calls = harness._wire_runner(monkeypatch, {"AAA": 1.0}, rebalance_result={"dry_run": False})
    fake = runner_mod.load_model_bundle(None)
    fake.update(bundle(version))
    monkeypatch.setattr(runner_mod, "load_model_bundle", lambda p: dict(fake))
    return calls


def test_runner_records_the_bundle_on_a_live_main_run_only(tmp_path, monkeypatch):
    mc = harness.make_mc(tmp_path, exec_style="marketable_limit", name="combo_v2_process")
    prev = runner_mod._previous_session_iso(harness._today_ny())
    panel = harness._panel([prev])
    _wire(monkeypatch, V2026)
    save_state({"last_rebalance": None, "history": []}, mc)
    # a dry run and the pre-open stage write nothing
    runner_mod.run_single_model(mc, panel, pd.DataFrame(), macro_data={}, dry_run=True, stage="main")
    assert BUNDLE_HISTORY_KEY not in load_state(mc)
    runner_mod.run_single_model(mc, panel, pd.DataFrame(), macro_data={}, stage="main")
    hist = load_state(mc)[BUNDLE_HISTORY_KEY]
    assert [r["version"] for r in hist] == [V2026] and hist[0]["date"] == runner_mod._session_iso()
    # the swap: next live run on the new bundle
    _wire(monkeypatch, V2027)
    runner_mod.run_single_model(mc, panel, pd.DataFrame(), macro_data={}, force=True, stage="main")
    hist = load_state(mc)[BUNDLE_HISTORY_KEY]
    assert [(r["version"], r["previous"]) for r in hist] == [(V2026, None), (V2027, V2026)]
    assert hist[1]["selection"]["seal_sha256"].startswith("e64ca686")
    # and only once
    runner_mod.run_single_model(mc, panel, pd.DataFrame(), macro_data={}, force=True, stage="main")
    assert len(load_state(mc)[BUNDLE_HISTORY_KEY]) == 2


def test_runner_records_the_bundle_on_a_day_without_a_rebalance(tmp_path, monkeypatch):
    """Most days the run stops at "no rebalance due" — the swap row must be
    written on that path too (2027-01-04 is such a day for all three slots)."""
    from datetime import datetime
    mc = harness.make_mc(tmp_path, exec_style="marketable_limit", name="combo_v2_process")
    _wire(monkeypatch, V2027)
    monkeypatch.setattr("core.gate_update.maybe_daily_gate_update", lambda *a, **kw: None)
    save_state({"last_rebalance": datetime.now().isoformat(), "history": [],
                BUNDLE_HISTORY_KEY: [{"date": "2026-12-28", "version": V2026, "previous": None}]}, mc)
    calls = []
    monkeypatch.setattr(runner_mod, "rebalance_portfolio",
                        lambda *a, **kw: calls.append(1) or {"dry_run": False})
    prev = runner_mod._previous_session_iso(harness._today_ny())
    runner_mod.run_single_model(mc, harness._panel([prev]), pd.DataFrame(), macro_data={}, stage="main")
    st = load_state(mc)
    assert calls == []                                          # no rebalance happened
    assert [(r["version"], r["previous"]) for r in st[BUNDLE_HISTORY_KEY]] == [(V2026, None), (V2027, V2026)]
