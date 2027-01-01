import json
import re

import pytest

from experiments.decision_models import run_decision as rd


def row(label, p, sid="1"):
    return {"subject_id": sid, "label": label, "p_depressed": p, "split": "test", "transcript_sha256": "x"}


def test_metrics_highest_probability_wins():
    m = rd.metrics([row(1, .9), row(1, .4), row(0, .1), row(0, .6)])
    assert (m["pred_pos"], m["errors"]) == (2, 2)
    assert m["macro_f1"] == pytest.approx(.5)
    assert m["auroc"] == pytest.approx(.75)
    assert m["brier"] == pytest.approx((.01 + .36 + .01 + .36) / 4)


def test_metrics_no_positive_prediction():
    m = rd.metrics([row(1, .2), row(0, .1), row(0, .1)])
    assert m["pos_f1"] == 0 and m["macro_f1"] == pytest.approx(.4)


def test_batches_cover_everyone_once():
    b = rd.batches(list(range(107)), 16)
    assert len(b) == 7 and len(b[-1]) == 11
    assert sorted(i for g in b for i in g) == list(range(107))


def test_lr_schedule():
    f = [rd.lr_factor(s, 140, 14) for s in range(140)]
    assert 0 < f[0] < f[13] == 1.0
    assert all(a >= b for a, b in zip(f[13:], f[14:])) and f[-1] > 0


def test_lora_targets():
    ok = re.compile(rd.LORA_TARGETS)
    assert ok.fullmatch("model.layers.33.self_attn.q_proj")
    assert ok.fullmatch("model.layers.0.mlp.down_proj")
    assert ok.fullmatch("model.language_model.layers.7.self_attn.v_proj")
    assert ok.fullmatch("language_model.layers.7.mlp.up_proj")
    assert not ok.fullmatch("lm_head")
    assert not ok.fullmatch("model.vision_tower.encoder.layers.7.self_attn.q_proj")
    assert not ok.fullmatch("model.layers.1.linear_attn.out_proj")


def test_lora_module_counts():
    names = [f"model.layers.{i}.mlp.{p}.lora_A" for i in range(4) for p in ("gate_proj", "up_proj", "down_proj")]
    names += [f"model.layers.3.self_attn.{p}.lora_A" for p in ("q_proj", "k_proj", "v_proj", "o_proj")]
    reached = rd.lora_modules(names)
    rd.check_lora_modules(reached, 4, ["linear_attention"] * 3 + ["full_attention"], False)
    with pytest.raises(RuntimeError):
        rd.check_lora_modules(reached, 4, [], False)


def test_tie_counts_as_depressed():
    assert rd.metrics([row(1, .5), row(0, .4)])["errors"] == 0


def test_load_subjects_and_conflicts(tmp_path):
    def rec(sid, split, label):
        return json.dumps({"subject_id": sid, "split_original": split, "label": label,
                           "full_participant_transcript": "hello"})
    f = tmp_path / "m.jsonl"
    f.write_text("\n".join([rec(400, "test", 0), rec(301, "train", 1), rec(301, "train", 1)]))
    assert [s["subject_id"] for s in rd.load_subjects(f)] == ["301", "400"]
    f.write_text("\n".join([rec(301, "train", 1), rec(301, "test", 1)]))
    with pytest.raises(ValueError):
        rd.load_subjects(f)


def test_reference_comparison(tmp_path):
    f = tmp_path / "r.jsonl"
    f.write_text(json.dumps({"subject_id": "1", "noul_depressed": .6, "transcript_sha256": "x"}))
    c = rd.compare_with_reference([row(1, .45)], f)
    assert c["decision_flips"] == 1 and c["same_transcript"] == 1
    assert c["max_abs_diff"] == pytest.approx(.15)


def test_prompt_is_the_qwen_lora_prompt():
    from src.data.runtime import render_user_prompt_text
    from src.data.prompt_context import resolve_system_prompt
    from src.utils import load_yaml
    config = load_yaml("configs/main/daic_text_only_harmonized_selmacrof1_likelihood_v1_promptcontext_v1_qwen38_27b.yaml")
    assert resolve_system_prompt(config) == rd.GUIDANCE

    from experiments.decision_models.backends import Qwen

    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            return messages
    q = Qwen.__new__(Qwen)
    q.tokenizer, q.system, q.question, q.labels = Tokenizer(), rd.GUIDANCE, rd.QUESTION, rd.LABELS
    system, user = q.prompt("hello there")
    assert system["content"] == rd.GUIDANCE
    assert user["content"] == render_user_prompt_text(config, "hello there")


def test_request_options_and_index():
    first = list(rd.build_request("x")["questions"]["label"]["criteria"])
    swapped = list(rd.build_request("x", reverse=True)["questions"]["label"]["criteria"])
    assert first == ["Depressed", "Non-depressed"] and swapped == first[::-1]
    assert [first[i] for i in rd.option_index(first)] == list(rd.LABELS)
    assert [swapped[i] for i in rd.option_index(swapped)] == list(rd.LABELS)
    with pytest.raises(RuntimeError):
        rd.option_index(["yes", "no"])


def test_v3_instructions_are_the_paper_prompt():
    from experiments.manyshot_qwen_explain.prompt_v3 import DECIDE_FORMAT, system_prompt_decide
    text = rd.build_request("x", prompt="v3_decide")["questions"]["label"]["instructions"]
    assert text + "\n\n" + DECIDE_FORMAT == system_prompt_decide("daic", 0)
    assert text.endswith("Classify the participant whose transcript follows.") and "JSON" not in text
    assert rd.build_request("x")["questions"]["label"]["instructions"] == f"{rd.GUIDANCE}\n\n{rd.QUESTION}"
