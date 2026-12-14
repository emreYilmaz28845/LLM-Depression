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


def test_manyshot_folds_build_and_parse_computes_fold_mean(tmp_path):
    scores = {"t0": 5.0, "t1": 20.0, "t2": 6.0, "t3": 25.0}
    man = tmp_path / "m.jsonl"
    _manifest(man, scores)
    folds_csv = tmp_path / "folds.csv"
    folds_csv.write_text(
        "dataset,subject_id,fold,role,label\n"
        "turkish,t0,0,test,0\nturkish,t1,0,test,1\nturkish,t2,0,train,0\nturkish,t3,0,train,1\n"
        "turkish,t2,1,test,0\nturkish,t3,1,test,1\nturkish,t0,1,train,0\nturkish,t1,1,train,1\n"
    )
    prompts = tmp_path / "prompts_turkish_ms.jsonl"
    kz.build("turkish", man, prompts, allow_other_manifest=True, protocol="folds",
             folds_csv=folds_csv, n_shots=-1, shot_seed=0)
    rows = [json.loads(x) for x in prompts.read_text().splitlines()]
    assert len(rows) == 4
    assert all(r["n_shots"] == 2 for r in rows)
    assert len({r["system_sha256"] for r in rows}) == 2
    for r in rows:
        assert f"words of {r['subject_id']}" not in r["system"]
        assert f"words of {r['subject_id']}" in r["user"]
    raw = tmp_path / "raw"
    raw.mkdir()
    for r in rows:
        lab = "Depressed" if r["label"] == 1 else "Non-depressed"
        content = json.dumps({"explanation": "ok", "label": lab})
        (raw / f"{r['key']}.json").write_text(json.dumps(
            {"choices": [{"message": {"content": content}, "finish_reason": "stop"}], "usage": {}, "_seconds": 1}))
    m = kz.parse(prompts, raw, tmp_path / "out")
    assert m["complete"] and m["fold_mean_macro_f1"] == 1.0 and set(m["per_fold"]) == {"0", "1"}


def test_kimi_chat_client_warm_prefix_orders_first_per_group(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from experiments.kimi_v3 import kimi_chat_client as kc

    order = []

    def fake_call(url, model, row, max_tokens, thinking, timeout):
        order.append(row["key"])
        return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2}, "_seconds": 0.1}

    monkeypatch.setattr(kc, "call", fake_call)
    rows = [
        {"key": "f0_a", "system": "s0", "user": "u0", "system_sha256": "h0"},
        {"key": "f0_b", "system": "s0", "user": "u1", "system_sha256": "h0"},
        {"key": "f1_a", "system": "s1", "user": "u2", "system_sha256": "h1"},
        {"key": "f1_b", "system": "s1", "user": "u3", "system_sha256": "h1"},
    ]
    args = SimpleNamespace(url="http://127.0.0.1:8000", model="kimi-k31-pro", max_tokens=16,
                           thinking=False, workers=4, timeout=10, warm_prefix=True)
    total, n_err = kc.run_rows(rows, tmp_path, args)
    assert total == 4 and n_err == 0
    assert order[0] == "f0_a" and order[1] == "f0_b"
    assert order[2] == "f1_a" and order[3] == "f1_b"
