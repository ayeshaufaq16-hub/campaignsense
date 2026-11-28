from campaignsense.agent import LLMError, parse_report, run_agent
from campaignsense.tools import Toolbox
from campaignsense.validator import extract_claims, is_supported, validate_report


def test_toolbox_ledger_and_errors(clean_df):
    box = Toolbox(clean_df)
    eid, res = box.call("summarize_period", {"days": 7})
    assert eid == "E1" and res["period_days"] == 7
    _, bad = box.call("compare_segments", {"dimension": "nope"})
    assert "error" in bad
    _, unknown = box.call("not_a_tool", {})
    assert "error" in unknown
    _, wrong_args = box.call("summarize_period", {"foo": 1})
    assert "error" in wrong_args
    assert len(box.ledger) == 4


def test_compare_segments_flags_thin_data(clean_df):
    box = Toolbox(clean_df)
    _, res = box.call("compare_segments", {"dimension": "audience", "days": 30})
    assert {s["audience"] for s in res["segments"]} == {"retargeting", "lookalike", "interest",
                                                         "broad"}
    assert all("enough_data" in s for s in res["segments"])


def test_extract_claims_ignores_dates_and_ids():
    claims = extract_claims("On 2026-10-03 CTR for AS01 fell 35.2% to $12.40 in Campaign A.")
    values = sorted(v for _, v, _ in claims)
    assert values == [12.4, 35.2]


def test_is_supported_rounding_and_scaling():
    assert is_supported(3.1, 1, [3.14159])
    assert not is_supported(3.3, 1, [3.14159])
    assert is_supported(1000.0, 0, [1004.0])  # within 1%


def test_validator_removes_fabrications(clean_df):
    box = Toolbox(clean_df)
    eid, res = box.call("summarize_period", {"days": 7})
    spend = res["current_period"]["spend"]
    good = {"title": "t", "claim": f"Spend was ${spend}.", "evidence": [eid], "action": "a",
            "confidence": "high"}
    fake_num = dict(good, claim="Spend was $123456789.")
    fake_ent = dict(good, claim=f"Spend was ${spend} on AS99.")
    no_ev = dict(good, evidence=[])
    out = validate_report([good, fake_num, fake_ent, no_ev], box.ledger, {"AS01"})
    assert [f["claim"] for f in out.findings] == [good["claim"]]
    assert len(out.removed) == 3
    assert out.grounding_rate is not None and out.grounding_rate < 1


def test_offline_agent_report_is_fully_grounded(clean_df):
    rep = run_agent(clean_df, "offline")
    assert rep["writer"] == "offline"
    assert rep["findings"] and not rep["removed_findings"]
    assert rep["grounding"]["grounding_rate_before_validator"] == 1.0
    assert all(f["confidence"] in {"high", "medium", "low"} for f in rep["findings"])


class FakeProvider:
    """Stands in for an LLM: calls one tool, then returns a report with one made-up number."""

    name = "fake"

    def run(self, system, user, run_tool, max_steps=8):
        eid, res = run_tool("summarize_period", {"days": 7})
        spend = res["current_period"]["spend"]
        return (
            '```json\n{"summary": "s", "findings": ['
            f'{{"title": "Spend", "claim": "Spend was ${spend}.", "evidence": ["{eid}"],'
            ' "action": "a", "confidence": "high"},'
            f'{{"title": "Made up", "claim": "ROAS hit 42.42.", "evidence": ["{eid}"],'
            ' "action": "a", "confidence": "high"}]}\n```'
        )


def test_llm_path_with_fake_provider(clean_df):
    rep = run_agent(clean_df, FakeProvider())
    assert rep["writer"] == "fake"
    assert len(rep["findings"]) == 1
    assert rep["removed_findings"][0]["title"] == "Made up"


def test_parse_report_errors():
    import pytest

    with pytest.raises(LLMError):
        parse_report("no json here")
    with pytest.raises(LLMError):
        parse_report('{"summary": "x"}')
    with pytest.raises(LLMError):
        parse_report("{bad json}")
