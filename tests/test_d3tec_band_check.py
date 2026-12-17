"""Unit tests for Todo #17 D3TEC/TR/Androids PHQ-8 items runner."""
from __future__ import annotations

import json
from pathlib import Path

from experiments.d3tec_band_check import run_phq8_items_vllm as mod


def test_parse_phq8_items_answer_valid_and_evidence():
    payload = {
        "items": [
            {"item": i, "score": 2 if i <= 5 else 0, "evidence": "me siento solo" if i <= 5 else "none", "reason": "ok"}
            for i in range(1, 9)
        ],
        "explanation": "Overall summary.",
    }
    label, exp, items = mod.parse_phq8_items_answer(f"```json\n{json.dumps(payload)}\n```")
    assert label == 1
    assert exp == "Overall summary."
    assert items is not None and len(items) == 8
    assert sum(x["score"] for x in items) == 10
    assert sum(mod.has_item_evidence(x["evidence"]) for x in items) == 5


def test_parse_phq8_items_answer_rejects_out_of_range():
    payload = {
        "items": [{"item": i, "score": 4 if i == 4 else 1, "evidence": "none", "reason": "ok"} for i in range(1, 9)],
        "explanation": "Bad score.",
    }
    label, _, items = mod.parse_phq8_items_answer(json.dumps(payload))
    assert label is None and items is None


def test_load_d3tec_subjects_filters_prompt_ids(tmp_path: Path):
    manifest = tmp_path / "d3tec.jsonl"
    rows = []
    for pid in range(27):
        rows.append({
            "dataset": "d3tec",
            "subject_id": "001",
            "prompt_id": pid,
            "full_response_transcript": f"resp_{pid}",
            "label": 1,
            "phq9_score": 12,
        })
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    s15 = mod.load_d3tec_subjects(manifest, mod.D3TEC_PERSONAL_PIDS)
    assert "001" in s15
    assert s15["001"]["score"] == 12.0
    assert "[Response 14]\nresp_14" in s15["001"]["text"]
    assert "[Response 15]" not in s15["001"]["text"]

    s27 = mod.load_d3tec_subjects(manifest, mod.D3TEC_ALL_PIDS)
    assert "[Response 26]\nresp_26" in s27["001"]["text"]


def test_parse_writes_aggregate_summary_without_subject_ids(tmp_path: Path):
    prompts = tmp_path / "prompts.jsonl"
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "out"
    raw_dir.mkdir()

    prows = [
        {
            "key": "turkish_SECRET_ID_123",
            "arm": "turkish",
            "dataset": "turkish",
            "subject_id": "SECRET_ID_123",
            "fold": 0,
            "label": 1,
            "score": 20.0,
            "system_sha256": "abc",
        },
        {
            "key": "turkish_SECRET_ID_456",
            "arm": "turkish",
            "dataset": "turkish",
            "subject_id": "SECRET_ID_456",
            "fold": 0,
            "label": 0,
            "score": 5.0,
            "system_sha256": "abc",
        },
    ]
    prompts.write_text("".join(json.dumps(p) + "\n" for p in prows), encoding="utf-8")
    ans1 = {
        "items": [{"item": i, "score": 2, "evidence": "SECRET_QUOTE" if i == 1 else "none", "reason": "r"} for i in range(1, 9)],
        "explanation": "SECRET_EXPLANATION",
    }
    ans2 = {
        "items": [{"item": i, "score": 0, "evidence": "none", "reason": "r"} for i in range(1, 9)],
        "explanation": "Healthy.",
    }
    (raw_dir / "turkish_SECRET_ID_123.json").write_text(
        json.dumps({"choices": [{"message": {"content": json.dumps(ans1)}, "finish_reason": "stop"}]}),
        encoding="utf-8",
    )
    (raw_dir / "turkish_SECRET_ID_456.json").write_text(
        json.dumps({"choices": [{"message": {"content": json.dumps(ans2)}, "finish_reason": "stop"}]}),
        encoding="utf-8",
    )

    summary = mod.parse(prompts, raw_dir, out_dir, "Qwen3.8-27B")
    text = (out_dir / "aggregate_summary.json").read_text(encoding="utf-8")
    assert "SECRET_ID_123" not in text
    assert "SECRET_ID_456" not in text
    assert "SECRET_QUOTE" not in text
    assert "SECRET_EXPLANATION" not in text
    assert summary["pooled"]["macro_f1"] == 1.0
    assert summary["auroc"] == 1.0
    assert summary["spearman"] == 1.0
    assert summary["mean_items_with_evidence"] == 0.5
