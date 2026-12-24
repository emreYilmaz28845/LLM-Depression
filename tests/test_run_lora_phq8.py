"""Unit tests for experiments/manyshot_qwen_explain/run_lora_phq8.py."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from experiments.manyshot_qwen_explain import prompt_phq8_yesno, run_lora_phq8
from experiments.manyshot_qwen_explain.run_qwen_manyshot_explain import prompt_texts


def _make_best_model(base: Path, name: str = "best_model") -> Path:
    d = base / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "adapter_config.json").write_text(json.dumps({"r": 16, "lora_alpha": 32, "peft_version": "0.19.1"}))
    (d / "adapter_model.safetensors").write_bytes(b"fake-weights")
    (base / "run_config.yaml").write_text("seed: 1337\n")
    return d


def test_validate_best_model_rejects_last_model(tmp_path: Path) -> None:
    last_dir = _make_best_model(tmp_path, name="last_model")
    with pytest.raises(ValueError, match="non-best_model"):
        run_lora_phq8.validate_best_model_dir(last_dir)

    best_dir = _make_best_model(tmp_path, name="best_model")
    meta = run_lora_phq8.validate_best_model_dir(best_dir)
    assert meta["checkpoint_role"] == "best_model"
    assert meta["lora_r"] == 16
    assert meta["run_config_sha256"] is not None


def test_prompt_byte_identical_to_zeroshot_phq8() -> None:
    for dataset in ("daic", "turkish"):
        sys_a = prompt_phq8_yesno.phq8_system_prompt(dataset, yesno=False)
        sys_b, _ = prompt_texts(dataset, {"target": {"text": "hello"}}, prompt="zeroshot_phq8")
        assert sys_a == sys_b


def test_compute_phq8_metrics_strict_invalid_and_correlation() -> None:
    records = [
        {"subject_id": "1", "label": 1, "score": 16.0, "pred": 1, "phq8_total": 14, "finished": True, "fold": 0},
        {"subject_id": "2", "label": 0, "score": 4.0, "pred": 0, "phq8_total": 3, "finished": True, "fold": 0},
        # Invalid prediction (pred=None) must count as wrong in strict binary metrics
        {"subject_id": "3", "label": 1, "score": 12.0, "pred": None, "phq8_total": None, "finished": False, "fold": 1},
        {"subject_id": "4", "label": 0, "score": 2.0, "pred": 0, "phq8_total": 1, "finished": True, "fold": 1},
    ]
    res = run_lora_phq8.compute_phq8_metrics(records, dataset="daic", has_folds=True)
    assert res["pooled"]["invalid"] == 1
    assert res["pooled"]["confusion"] == {"tp": 1, "fn": 1, "fp": 0, "tn": 2}
    assert res["finished"] == 3
    assert res["truncated"] == 1
    assert res["n_valid_phq8"] == 3
    assert res["score_correlation"]["mae"] == round((2.0 + 1.0 + 1.0) / 3, 4)
    assert res["fold_mean"]["n_folds"] == 2
