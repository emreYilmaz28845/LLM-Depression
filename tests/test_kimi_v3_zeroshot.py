import json

from experiments.kimi_v3 import kimi_v3_zeroshot as kz
from experiments.manyshot_qwen_explain import run_qwen_manyshot_explain as ms


def _manifest(path, scores):
    with path.open("w") as f:
        for sid, score in scores.items():
            for cond in ("pos_only_t17", "negative_only_t17"):
                f.write(json.dumps({"dataset": "turkish", "subject_id": sid, "dataset_variant": cond,
                                    "sample_id": f"{sid}_{cond}_1", "chunk_id": "1", "question_id": "",
                                    "audio_path": f"/a/{sid}/{cond}/1.wav", "transcript": f"words of {sid}",
                                    "label": int(score >= 17), "score": score}) + "\n")


def test_build_uses_the_qwen_zero_shot_text_and_parse_scores(tmp_path):
    scores = {"t0": 5.0, "t1": 15.0, "t2": 20.0, "t3": 30.0}
    man = tmp_path / "m.jsonl"
    _manifest(man, scores)
    prompts = tmp_path / "prompts_turkish.jsonl"
    kz.build("turkish", man, prompts, allow_other_manifest=True)
    rows = [json.loads(x) for x in prompts.read_text().splitlines()]
    assert [r["subject_id"] for r in rows] == sorted(scores) and all(r["key"].startswith("turkish_") for r in rows)
    subjects = ms.load_subjects("turkish", man)
    sys_q, user_q = ms.prompt_texts("turkish", {"target": subjects["t2"], "shots": []}, "v3_advisor")
    r2 = next(r for r in rows if r["subject_id"] == "t2")
    assert (r2["system"], r2["user"]) == (sys_q, user_q) and "Example" not in r2["system"]
    raw = tmp_path / "raw"
    raw.mkdir()
    answers = {"t0": "Non-depressed", "t1": "Non-depressed", "t2": "Depressed"}  # t3 missing
    for sid, lab in answers.items():
        content = 'x {"explanation": "because", "label": "%s"}' % lab
        (raw / f"turkish_{sid}.json").write_text(json.dumps(
            {"choices": [{"message": {"content": content}, "finish_reason": "stop"}], "usage": {}, "_seconds": 1}))
    m = kz.parse(prompts, raw, tmp_path / "out")
    recs = [json.loads(x) for x in (tmp_path / "out" / "responses.jsonl").read_text().splitlines()]
    assert [(r["subject_id"], r["pred"], r["explanation"]) for r in recs] == [
        ("t0", 0, "because"), ("t1", 0, "because"), ("t2", 1, "because")]
    assert m["missing"] == 1 and not m["complete"] and m["macro_f1"] == 1.0


def test_phq8_prompt_matches_qwen_and_parses_item_totals(tmp_path):
    scores = {"t0": 5.0, "t1": 15.0, "t2": 20.0, "t3": 30.0}
    man = tmp_path / "m.jsonl"
    _manifest(man, scores)
    prompts = tmp_path / "prompts_turkish.jsonl"
    kz.build("turkish", man, prompts, allow_other_manifest=True, prompt="zeroshot_phq8")
    rows = [json.loads(x) for x in prompts.read_text().splitlines()]
    subjects = ms.load_subjects("turkish", man)
    sys_q, user_q = ms.prompt_texts("turkish", {"target": subjects["t1"], "shots": []}, "zeroshot_phq8")
    r1 = next(r for r in rows if r["subject_id"] == "t1")
    assert (r1["system"], r1["user"]) == (sys_q, user_q) and r1["prompt"] == "zeroshot_phq8"
    assert "PHQ-8" in r1["system"]
    raw = tmp_path / "raw"
    raw.mkdir()
    items = {"t0": [0] * 8, "t1": [1] * 8, "t2": [2, 2, 2, 1, 1, 1, 0, 0], "t3": [3] * 8}  # totals 0, 8, 9, 24
    for sid, it in items.items():
        content = json.dumps({"items": it, "explanation": "why"})
        (raw / f"turkish_{sid}.json").write_text(json.dumps(
            {"choices": [{"message": {"content": content}, "finish_reason": "stop"}], "usage": {}, "_seconds": 1}))
    m = kz.parse(prompts, raw, tmp_path / "out")
    recs = {r["subject_id"]: r for r in map(json.loads, (tmp_path / "out" / "responses.jsonl").read_text().splitlines())}
    assert [recs[s]["pred"] for s in sorted(recs)] == [0, 0, 0, 1]  # sum >= 10
    assert [recs[s]["phq8_total"] for s in sorted(recs)] == [0, 8, 9, 24]
    assert m["auroc_phq8_total"] == 1.0 and m["spearman_phq8_total_vs_score"] == 1.0 and m["complete"]
