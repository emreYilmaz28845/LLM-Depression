"""LoRA on the v3 direct-label prompt: same text as zero-shot, label-only target, one Turkish row per person."""

from pathlib import Path

import pytest
import yaml

from src.data.prompt_context import V3_DECIDE_ASSISTANT_PREFIX, resolve_system_prompt
from src.data.runtime import _base_example_from_row, build_examples

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs/experiments/text_accum4"
TR = "turkish_pooled_t17_text_only_harmonized_selmacrof1_likelihood_v1"
PAIRS = {
    "daic": (
        "daic_text_only_harmonized_selmacrof1_likelihood_v1_accum4w10",
        "daic_text_only_harmonized_selmacrof1_likelihood_v1_accum4w10_v3decide",
    ),
    "turkish": (f"{TR}_promptcontext_v1_qwen38_27b_accum4w10", f"{TR}_qwen38_27b_accum4w10_v3decide"),
}


def _load(name):
    return yaml.safe_load((CONFIG_DIR / f"{name}.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize("dataset", PAIRS)
def test_only_prompt_and_turkish_layout_change(dataset):
    old, new = (_load(name) for name in PAIRS[dataset])
    for config in (old, new):
        config.pop("prompt")
        config.pop("recipe_id")
    if dataset == "turkish":
        assert new["data"].pop("turkish_pooled_text_layout") == "joined_sets"
        old["evaluation"].pop("subject_score_aggregation")
    assert old == new


def _turkish_rows(subject):
    return [
        {"dataset": "turkish", "dataset_variant": v, "subject_id": subject, "sample_id": f"{subject}_{v}_{i}",
         "question_id": f"{v}_{i}", "transcript": f"{v} answer {i}", "label": 1, "label_text": "Depressed"}
        for v in ("negative_only_t17", "pos_only_t17") for i in (1, 2)
    ]


def test_turkish_has_one_joined_example_per_participant():
    config = _load(PAIRS["turkish"][1])
    examples = build_examples(_turkish_rows("s1") + _turkish_rows("s2"), config, "train")
    assert [e["sample_id"] for e in examples] == ["s1", "s2"]
    expected = (
        "[Positive question set]\npos_only_t17 answer 1\npos_only_t17 answer 2\n\n"
        "[Negative question set]\nnegative_only_t17 answer 1\nnegative_only_t17 answer 2"
    )
    assert examples[0]["transcript"] == expected
    assert examples[0]["prompt_user_text"] == (
        f"### Participant (classify this one)\nTranscript:\n{expected}\n\nReturn the JSON object now."
    )


def test_training_adds_only_the_label_after_the_fixed_prefix():
    config = _load(PAIRS["turkish"][1])
    example = build_examples(_turkish_rows("s1"), config, "train")[0]
    assert example["prompt_text"].endswith("<|im_start|>assistant\n" + V3_DECIDE_ASSISTANT_PREFIX)
    assert example["training_text"] == example["prompt_text"] + "Depressed<|im_end|>\n"


def test_old_prompt_is_unchanged():
    config = _load(PAIRS["daic"][0])
    row = {"dataset": "daic", "subject_id": "1", "sample_id": "1", "transcript": "hi", "label": 0,
           "label_text": "Non-depressed"}
    example, _ = _base_example_from_row(row, config, 0)
    assert example["prompt_text"].endswith("<|im_start|>assistant\n")
    assert resolve_system_prompt(config).startswith("You are classifying a participant's depression study label")


def test_joined_layout_rejects_pair_aggregation():
    config = _load(PAIRS["turkish"][1])
    config["evaluation"]["subject_score_aggregation"] = "turkish_pooled_text_pair_mean_margin_strict_v1"
    with pytest.raises(ValueError, match="joined_sets"):
        build_examples(_turkish_rows("s1"), config, "train")
