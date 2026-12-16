from __future__ import annotations

import json
from pathlib import Path

from experiments.kimi_v3 import audit_daic_ellie_questions as ellie
from experiments.kimi_v3 import phq8_topic_coverage as cov


def test_system_prompt_has_no_scoring_request() -> None:
    p = cov.SYSTEM_PROMPT.lower()
    assert "do not score severity" in p
    assert "do not judge whether the participant is depressed" in p
    for key in cov.ITEM_KEYS:
        assert key in cov.SYSTEM_PROMPT


def test_parse_topic_response_clean_and_fenced() -> None:
    transcript = "I sleep great every night. Lately I feel really tired at work and have no energy."
    payload = {
        "anhedonia": {"mentioned": False, "status": "not_mentioned", "quote": ""},
        "depressed_mood": {"mentioned": False, "status": "not_mentioned", "quote": ""},
        "sleep": {"mentioned": True, "status": "symptom_absent_or_normal", "quote": "I sleep great every night"},
        "tired_energy": {"mentioned": True, "status": "symptom_present", "quote": "feel really tired at work"},
        "appetite": {"mentioned": False, "status": "not_mentioned", "quote": ""},
        "failure_guilt": {"mentioned": False, "status": "not_mentioned", "quote": ""},
        "concentrating": {"mentioned": False, "status": "not_mentioned", "quote": ""},
        "psychomotor": {"mentioned": False, "status": "not_mentioned", "quote": ""},
    }
    raw_fenced = "```json\n" + json.dumps(payload) + "\n```"
    parsed, errors = cov.parse_topic_response(raw_fenced, transcript)
    assert errors == []
    assert parsed is not None
    assert parsed["sleep"]["mentioned"] is True
    assert parsed["sleep"]["quote_grounded"] is True
    assert parsed["tired_energy"]["quote_grounded"] is True
    assert parsed["appetite"]["mentioned"] is False
    assert parsed["appetite"]["quote_grounded"] is None


def test_parse_topic_response_rejects_contradiction() -> None:
    payload = {k: {"mentioned": False, "status": "not_mentioned", "quote": ""} for k in cov.ITEM_KEYS}
    payload["sleep"] = {"mentioned": True, "status": "not_mentioned", "quote": ""}
    parsed, errors = cov.parse_topic_response(json.dumps(payload), "I sleep well")
    assert parsed is None
    assert any("contradiction" in e for e in errors)


def test_cohen_kappa_binary() -> None:
    assert cov._cohen_kappa_binary([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    assert cov._cohen_kappa_binary([1, 0, 1, 0], [0, 1, 0, 1]) == -1.0


def test_audit_ellie_transcripts(tmp_path: Path) -> None:
    t1 = tmp_path / "300_TRANSCRIPT.csv"
    t1.write_text(
        "start_time\tstop_time\tspeaker\tvalue\n"
        "0.0\t2.0\tEllie\thow easy is it for you to get a good night's sleep\n"
        "2.0\t4.0\tParticipant\tpretty easy\n"
        "4.0\t6.0\tEllie\twhat do you do to relax\n"
    )
    t2 = tmp_path / "301_TRANSCRIPT.csv"
    t2.write_text(
        "start_time\tstop_time\tspeaker\tvalue\n"
        "0.0\t2.0\tEllie\thave you ever been diagnosed with depression\n"
        "2.0\t4.0\tParticipant\tno\n"
    )
    res = ellie.audit_ellie_transcripts(tmp_path)
    assert res["n_interviews"] == 2
    assert res["per_item"]["sleep"]["n_interviews_asked"] == 1
    assert res["per_item"]["anhedonia"]["n_interviews_asked"] == 1
    assert res["per_item"]["depressed_mood"]["n_interviews_asked"] == 1
    assert res["per_item"]["appetite"]["n_interviews_asked"] == 0
