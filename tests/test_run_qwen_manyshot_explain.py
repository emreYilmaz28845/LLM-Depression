import json
import time
from pathlib import Path

import pytest

from experiments.manyshot_qwen_explain import prompt_v3 as pv
from experiments.manyshot_qwen_explain import run_qwen_manyshot_explain as mod


class FakeTokenizer:
    """Qwen-style chat template; one token per character; '|' plays <|im_end|>."""

    eos_token_id = ord("|")

    def apply_chat_template(self, msgs, add_generation_prompt, enable_thinking, tokenize):
        assert add_generation_prompt and enable_thinking is False and tokenize is False
        text = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in msgs)
        return text + "<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def __call__(self, text, add_special_tokens=True):
        return {"input_ids": [ord(c) for c in text]}

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids)

    def convert_tokens_to_ids(self, token):
        return ord("|")


def _subjects(n, splits=None):
    out = {}
    for i in range(n):
        sid = str(300 + i)
        out[sid] = {"subject_id": sid, "split": (splits or (lambda k: "all"))(i), "label": int(i % 3 == 0),
                    "text": f"words of {sid}", "score": float(i)}
    return out


# --------------------------------------------------------------------------- prompt


def test_prompt_has_advisor_sentence_label_rules_and_explanation_first_format():
    for ds, rule in (("daic", "PHQ-8 >= 10"), ("turkish", "BDI >= 17"), ("d3tec", "PHQ-9 >= 10"),
                     ("androids", "DSM-5"), ("cmdc", "DSM-IV")):
        sp = pv.system_prompt(ds)
        assert "Base your answer on the examples in the prompt and explain your answer." in sp
        assert rule in sp
        assert sp.index('"explanation"') < sp.index('"label"')
        assert "most similar" not in sp  # advisor dropped the 2-3 similar examples requirement
    block = pv.shot_block([{"text": "a", "label": 1}, {"text": "b", "label": 0}])
    assert "### Example 1\nTranscript:\na\nLabel: Depressed" in block
    assert "### Example 2\nTranscript:\nb\nLabel: Non-depressed" in block


def test_parse_answer_and_cited_examples():
    assert pv.parse_answer('{"explanation": "Like Example 3.", "label": "Depressed"}') == (1, "Like Example 3.")
    assert pv.parse_answer('x {"explanation": "e", "label": "non-depressed"} y')[0] == 0
    assert pv.parse_answer('{"explanation": "e", "label": "unsure"}')[0] is None
    assert pv.parse_answer("Depressed")[0] is None
    assert pv.cited_examples("Example 12 (Depressed) and Examples 3 and 7, also example #5, Example 12") == [12, 3, 7, 5]
    assert pv.cited_examples("no numbers here") == []


# --------------------------------------------------------------------------- tasks


def test_daic_tasks_share_shots_and_exclude_test():
    subjects = _subjects(30, lambda i: ("train", "val", "test")[i % 3])
    tasks = mod.build_tasks("daic", subjects, 0)
    test_ids = {s for s, r in subjects.items() if r["split"] == "test"}
    assert {t["target"]["subject_id"] for t in tasks} == test_ids
    first = [s["subject_id"] for s in tasks[0]["shots"]]
    assert len(first) == 20 and not set(first) & test_ids
    assert all([s["subject_id"] for s in t["shots"]] == first for t in tasks)
    assert first == [s["subject_id"] for s in mod.build_tasks("daic", subjects, 0)[0]["shots"]]


def test_turkish_lopo_drops_only_the_target_from_one_global_order():
    subjects = _subjects(12)
    tasks = mod.build_tasks("turkish", subjects, 0)
    assert len(tasks) == 12
    order = None
    for t in tasks:
        ids = [s["subject_id"] for s in t["shots"]]
        assert len(ids) == 11 and t["target"]["subject_id"] not in ids
        full = ids[:]
        if order is None:
            order = full
        # removing the target from the global order gives the same relative order for everyone
        common = [s for s in order if s in ids]
        assert common == [s for s in ids if s in order]


def test_load_turkish_joins_both_question_sets_and_checks_label_rule():
    rows = []
    for sid, score in (("t1", 20.0), ("t2", 5.0)):
        for cond in ("pos_only_t17", "negative_only_t17"):
            for c in (2, 1):
                rows.append({"dataset": "turkish", "subject_id": sid, "dataset_variant": cond,
                             "sample_id": f"{sid}_{cond}_{c}", "chunk_id": str(c), "question_id": "",
                             "audio_path": f"/a/{sid}/{cond}/{c}.wav", "transcript": f"{cond} chunk {c}",
                             "label": int(score >= 17), "score": score})
    subjects = mod.load_turkish(rows)
    text = subjects["t1"]["text"]
    assert text.startswith("[Positive question set]\npos_only_t17 chunk 1\npos_only_t17 chunk 2")
    assert "[Negative question set]\nnegative_only_t17 chunk 1" in text
    assert subjects["t1"]["label"] == 1 and subjects["t2"]["label"] == 0
    rows[0] = {**rows[0], "label": 0}
    with pytest.raises(ValueError):
        mod.load_turkish(rows)
    bad = [{**r, "label": 0} for r in rows if r["subject_id"] == "t1"]
    with pytest.raises(ValueError, match="score >= 17"):
        mod.load_turkish(bad)


def test_plan_shares_daic_prefix_and_gives_each_lopo_target_its_own():
    r = mod.Renderer(FakeTokenizer())
    daic = mod.plan("daic", mod.build_tasks("daic", _subjects(9, lambda i: ("train", "val", "test")[i % 3]), 0), r)
    assert len({p["prefix_sha256"] for p in daic}) == 1
    tr = mod.plan("turkish", mod.build_tasks("turkish", _subjects(5), 0), r)
    assert len({p["prefix_sha256"] for p in tr}) == 5
    for p in daic + tr:
        text = "".join(chr(i) for i in p["prefix_ids"] + p["suffix_ids"])
        assert text.endswith("Return the JSON object now.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")
        assert p["target"]["text"] not in "".join(chr(i) for i in p["prefix_ids"])


def test_label_candidates_split_at_the_label_value():
    tok = FakeTokenizer()
    before, cands = mod.label_candidates(tok, '{"explanation": "x", "label": "Depressed"}')
    assert before == '{"explanation": "x", "label": "'
    assert ["".join(map(chr, c)) for c in cands] == ["Depressed", "Non-depressed"]
    assert mod.label_candidates(tok, "no label") is None


# --------------------------------------------------------------------------- generator (tiny real model)


@pytest.fixture(scope="module")
def tiny_generator():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    model = transformers.LlamaForCausalLM(cfg).eval()
    gen = object.__new__(mod.QwenGenerator)
    gen.torch, gen.model, gen.decoder, gen.head = torch, model, model.model, model.lm_head
    gen.device, gen.chunk = torch.device("cpu"), 5
    return gen


def test_generation_from_copied_prefix_cache_equals_fresh_prefill(tiny_generator):
    g = tiny_generator
    prefix, suffix = list(range(1, 23)), [30, 31, 32, 33, 34, 35, 36]
    cache = g.prefill(prefix)
    a, _ = g.generate(g.copy(cache), suffix, 12, eos=set())
    b, _ = g.generate(g.copy(cache), suffix, 12, eos=set())
    c, _ = g.generate(None, prefix + suffix, 12, eos=set())
    assert a == b == c and len(a) == 12
    g.chunk = 1000  # chunking does not change the answer
    d, _ = g.generate(None, prefix + suffix, 12, eos=set())
    g.chunk = 5
    assert d == a


def test_candidate_scores_match_a_full_forward(tiny_generator):
    torch = pytest.importorskip("torch")
    g = tiny_generator
    prefix, context, cands = list(range(1, 15)), [20, 21, 22], [[40, 41], [42, 43, 44]]
    scores = g.candidate_scores(g.copy(g.prefill(prefix)), context, cands)
    for cand, s in zip(cands, scores):
        ids = prefix + context + cand
        with torch.inference_mode():
            logits = g.model(input_ids=torch.tensor([ids])).logits[0].float()
        lp = torch.log_softmax(logits, -1)
        n = len(prefix + context)
        ref = float(torch.stack([lp[n - 1 + j, t] for j, t in enumerate(cand)]).mean())
        assert s == pytest.approx(ref, abs=1e-5)


# --------------------------------------------------------------------------- end to end (fake model)


class FakeGenerator:
    """Answers from a script keyed by the target transcript; checks the prefix is reused."""

    answers = {}

    def __init__(self, model_dir, chunk):
        self.prefills = 0

    def prefill(self, ids):
        self.prefills += 1
        return {"ids": list(ids)}

    def copy(self, cache):
        return {"ids": list(cache["ids"])}

    def generate(self, cache, suffix, max_new, eos):
        text = "".join(map(chr, suffix))
        for key, answer in self.answers.items():
            if f"words of {key}\n" in text:
                return [ord(c) for c in answer] + [ord("|")], True
        raise AssertionError("unknown target")

    def candidate_scores(self, cache, context, candidates):
        return [-0.1, -2.0]


def _write_daic_manifest(path: Path, n=12):
    with path.open("w") as f:
        for i in range(n):
            sid = str(300 + i)
            f.write(json.dumps({"subject_id": sid, "split_original": ("train", "val", "test")[i % 3],
                                "label": int(i % 2 == 0), "full_participant_transcript": f"words of {sid}"}) + "\n")


def test_main_end_to_end_resume_invalid_and_citations(tmp_path, monkeypatch):
    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: FakeTokenizer())
    manifest = tmp_path / "m.jsonl"
    _write_daic_manifest(manifest)
    # test subjects: 302 (label 1), 305 (0), 308 (1), 311 (0)
    FakeGenerator.answers = {
        "302": '{"explanation": "Similar to Example 1.", "label": "Depressed"}',
        "305": '{"explanation": "Unclear.", "label": "maybe"}',
        "308": '{"explanation": "Like Examples 2 and 3.", "label": "Non-depressed"}',
        "311": '{"explanation": "Calm.", "label": "Non-depressed"}',
    }
    out = tmp_path / "out"
    base = ["--dataset", "daic", "--manifest", str(manifest), "--model-dir", str(tmp_path),
            "--out-dir", str(out), "--allow-other-manifest"]
    with pytest.raises(SystemExit, match="not the daic reference"):
        mod.main(base[:-1])
    mod.main(base + ["--limit", "2"], generator_factory=FakeGenerator)
    assert len((out / "responses.jsonl").read_text().splitlines()) == 2
    mod.main(base, generator_factory=FakeGenerator)  # resumes: only the two missing targets
    recs = [json.loads(line) for line in (out / "responses.jsonl").read_text().splitlines()]
    assert [r["subject_id"] for r in recs] == ["302", "305", "308", "311"]
    by = {r["subject_id"]: r for r in recs}
    assert by["305"]["pred"] is None and by["305"]["pred_text"] == "INVALID"
    info = json.loads((out / "run_info.json").read_text())
    shots = info["example_subjects"]
    assert by["308"]["cited_examples"] == [{"number": 2, "subject_id": shots[1], "label": by["308"]["cited_examples"][0]["label"]},
                                           {"number": 3, "subject_id": shots[2], "label": by["308"]["cited_examples"][1]["label"]}]
    assert by["302"]["label_margin"] == pytest.approx(1.9)
    m = json.loads((out / "metrics.json").read_text())
    assert m["n_subjects"] == 4 and m["invalid"] == 1 and m["complete"]
    # 302 TP, 305 INVALID -> wrong (FP), 308 FN, 311 TN
    assert m["confusion"] == {"tp": 1, "fn": 1, "fp": 1, "tn": 1}
    assert info["manifest_is_reference"] is False


def test_reference_hashes_are_pinned():
    assert mod.REFERENCE_MANIFEST_SHA256["daic"].startswith("8d96abc2a411")
    assert mod.REFERENCE_MANIFEST_SHA256["turkish"].startswith("a0daf6658f11")


def test_metrics_match_sklearn():
    sk = pytest.importorskip("sklearn.metrics")
    import random as _r

    rng = _r.Random(3)
    recs = [{"label": rng.randint(0, 1), "pred": rng.choice([0, 1, None]), "label_margin": rng.random()}
            for _ in range(60)]
    m = mod.metrics(recs)
    y = [r["label"] for r in recs]
    p = [r["pred"] if r["pred"] is not None else 1 - r["label"] for r in recs]
    assert m["macro_f1"] == round(sk.f1_score(y, p, average="macro"), 4)
    assert m["positive_f1"] == round(sk.f1_score(y, p), 4)
    assert m["uar"] == round(sk.recall_score(y, p, average="macro"), 4)
    assert m["auroc_label_margin_secondary"] == round(sk.roc_auc_score(y, [r["label_margin"] for r in recs]), 4)


def test_shards_write_separate_files_and_metrics_need_all(tmp_path, monkeypatch):
    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: FakeTokenizer())
    manifest = tmp_path / "m.jsonl"
    _write_daic_manifest(manifest)
    FakeGenerator.answers = {s: '{"explanation": "e", "label": "Depressed"}' for s in ("302", "305", "308", "311")}
    out = tmp_path / "out"
    base = ["--dataset", "daic", "--manifest", str(manifest), "--model-dir", str(tmp_path),
            "--out-dir", str(out), "--allow-other-manifest"]
    mod.main(base + ["--shard", "0/2"], generator_factory=FakeGenerator)
    assert not (out / "metrics.json").exists()
    mod.main(base + ["--shard", "1/2"], generator_factory=FakeGenerator)
    a = [json.loads(x)["subject_id"] for x in (out / "responses.shard0of2.jsonl").read_text().splitlines()]
    b = [json.loads(x)["subject_id"] for x in (out / "responses.shard1of2.jsonl").read_text().splitlines()]
    assert a == ["302", "308"] and b == ["305", "311"]
    assert json.loads((out / "metrics.json").read_text())["n_subjects"] == 4


def test_smoke_gate(tmp_path):
    from experiments.manyshot_qwen_explain import check_smoke

    good = [{"subject_id": s, "pred": 1, "finished": True} for s in ("a", "b", "c")]
    (tmp_path / "responses.jsonl").write_text("\n".join(json.dumps(r) for r in good))
    (tmp_path / "checks.jsonl").write_text(json.dumps({"subject_id": "a", "determinism_identical": True,
                                                       "uncached_identical": False}))
    assert check_smoke.main([str(tmp_path)]) == 0
    (tmp_path / "responses.jsonl").write_text("\n".join(json.dumps({**r, "pred": None}) if r["subject_id"] == "b"
                                                        else json.dumps(r) for r in good))
    assert check_smoke.main([str(tmp_path)]) == 1
    (tmp_path / "responses.jsonl").write_text("\n".join(json.dumps(r) for r in good))
    (tmp_path / "checks.jsonl").write_text(json.dumps({"subject_id": "a", "determinism_identical": False}))
    assert check_smoke.main([str(tmp_path)]) == 1
    assert check_smoke.main([str(tmp_path), "--min-targets", "4"]) == 1


def test_time_budget_stops_cleanly_and_resumes(tmp_path, monkeypatch):
    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: FakeTokenizer())
    manifest = tmp_path / "m.jsonl"
    _write_daic_manifest(manifest)
    FakeGenerator.answers = {s: '{"explanation": "e", "label": "Depressed"}' for s in ("302", "305", "308", "311")}
    out = tmp_path / "out"
    base = ["--dataset", "daic", "--manifest", str(manifest), "--model-dir", str(tmp_path),
            "--out-dir", str(out), "--allow-other-manifest"]
    now = [0.0]

    def clock():  # every call advances 10 min: start + first target leave no room for a second one
        now[0] += 600.0
        return now[0]

    monkeypatch.setattr(mod, "_clock", clock)
    mod.main(base + ["--time-budget-min", "40"], generator_factory=FakeGenerator)
    first = [json.loads(x)["subject_id"] for x in (out / "responses.jsonl").read_text().splitlines()]
    assert first == ["302"]
    assert json.loads((out / "metrics.json").read_text())["complete"] is False
    monkeypatch.setattr(mod, "_clock", time.monotonic)
    mod.main(base + ["--time-budget-min", "40"], generator_factory=FakeGenerator)
    recs = [json.loads(x)["subject_id"] for x in (out / "responses.jsonl").read_text().splitlines()]
    assert recs == ["302", "305", "308", "311"]
    assert json.loads((out / "metrics.json").read_text())["complete"] is True


def test_zeroshot_phq8_uses_claude_v4_prompt_and_item_scores(tmp_path, monkeypatch):
    import transformers

    from experiments.manyshot_claude import run_claude_manyshot as claude

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: FakeTokenizer())
    manifest = tmp_path / "m.jsonl"
    _write_daic_manifest(manifest)
    FakeGenerator.answers = {
        "302": '{"items": [2, 2, 1, 2, 1, 1, 1, 0], "explanation": "e"}',   # 10 -> Depressed
        "305": '{"items": [1, 1, 1, 1, 1, 1, 1, 1], "explanation": "e"}',   # 8 -> Non-depressed
        "308": '{"items": [3, 3, 3], "explanation": "bad"}',                 # INVALID
        "311": '{"items": [0, 0, 0, 0, 0, 0, 0, 0], "explanation": "e"}',
    }
    task = mod.build_tasks("daic", mod.load_subjects("daic", manifest), 0, "zeroshot_phq8")[0]
    assert task["shots"] == []
    system, user = mod.prompt_texts("daic", task, "zeroshot_phq8")
    assert system == claude.SYSTEM_PROMPT_ZEROSHOT_V4 and user.startswith("### Participant (classify this one)")
    out = tmp_path / "out"
    base = ["--dataset", "daic", "--manifest", str(manifest), "--model-dir", str(tmp_path),
            "--out-dir", str(out), "--allow-other-manifest", "--prompt", "zeroshot_phq8"]
    mod.main(base, generator_factory=FakeGenerator)
    by = {r["subject_id"]: r for r in map(json.loads, (out / "responses.jsonl").read_text().splitlines())}
    assert by["302"]["pred"] == 1 and by["302"]["phq8_total"] == 10
    assert by["305"]["pred"] == 0 and by["305"]["phq8_items"] == [1] * 8
    assert by["308"]["pred"] is None and by["308"]["phq8_items"] is None
    assert by["302"]["label_margin"] is None and by["302"]["cited_examples"] == []
    info = json.loads((out / "run_info.json").read_text())
    assert info["prompt_version"] == "claude_zeroshot_v4" and "example_subjects" not in info
    tr = mod.build_tasks("daic", mod.load_subjects("daic", manifest), 0, "zeroshot_phq8", "traindev")
    assert {t["target"]["split"] for t in tr} == {"train", "val"} and len(tr) == 8
    with pytest.raises(ValueError, match="traindev needs the zero-shot"):
        mod.build_tasks("daic", mod.load_subjects("daic", manifest), 0, "v3_advisor", "traindev")


# --------------------------------------------------------------------------- shot-count curve (papermaxxing)


def test_n_shots_takes_a_prefix_of_the_same_fixed_order():
    subs = _subjects(20, lambda i: "test" if i < 5 else ("train" if i < 15 else "val"))
    full = mod.build_tasks("daic", subs, shot_seed=0)
    for n in (0, 4, 15):
        tasks = mod.build_tasks("daic", subs, shot_seed=0, n_shots=n)
        assert [s["subject_id"] for s in tasks[0]["shots"]] == [s["subject_id"] for s in full[0]["shots"][:n]]
        assert all(t["shots"] == tasks[0]["shots"] for t in tasks)
    with pytest.raises(ValueError):
        mod.build_tasks("daic", subs, shot_seed=0, n_shots=16)


def test_turkish_n_shots_is_a_lopo_prefix_without_the_target():
    subs = _subjects(8)
    full = mod.build_tasks("turkish", subs, shot_seed=0)
    for n in (0, 1, 3, 7):
        tasks = mod.build_tasks("turkish", subs, shot_seed=0, n_shots=n)
        for t, f in zip(tasks, full):
            assert t["target"] == f["target"] and t["shots"] == f["shots"][:n]
            assert t["target"]["subject_id"] not in {s["subject_id"] for s in t["shots"]}
            assert len(t["shots"]) == n
    with pytest.raises(ValueError):
        mod.build_tasks("turkish", subs, shot_seed=0, n_shots=8)


def test_zero_shot_twin_prompt_drops_only_the_example_parts():
    zs, ms = pv.system_prompt_zeroshot("daic"), pv.system_prompt("daic")
    assert "example" not in zs.lower() and "Explain your answer." in zs
    assert "PHQ-8 >= 10" in zs and zs.index('"explanation"') < zs.index('"label"')
    assert ms.split("\n\n")[0] == zs.split("\n\n")[0]  # same study + dataset context
    assert pv.system_with_shots("daic", []) == zs
    sysp, user = mod.prompt_texts("daic", {"shots": [], "target": {"text": "t"}})
    assert sysp == zs and user.startswith("### Participant (classify this one)")
    sysp, user = mod.prompt_texts("daic", {"shots": [{"text": "a", "label": 1}], "target": {"text": "t"}})
    assert sysp.startswith(ms) and user.startswith("### Final participant")


# --------------------------------------------------------------------------- LoRA-fold protocol (2026-12-01)


def _write_folds(path: Path, dataset_key: str, ids: list[str], labels: dict[str, int], k: int = 3):
    lines = ["fold,dataset,corpus,language,subject_id,label,label_text,role,daic_devpool_cv_holdout_fold"]
    for fold in range(k):
        for n, sid in enumerate(ids):
            role = "test" if n % k == fold else "train"
            lines.append(f"{fold},{dataset_key},C,L,{sid},{labels[sid]},x,{role},")
    lines.append("0,other,C,L,zzz,1,x,test,")  # other corpora are ignored
    path.write_text("\n".join(lines) + "\n")


def test_fold_tasks_use_only_the_fold_train_subjects_in_one_order(tmp_path):
    subjects = _subjects(12)
    ids = sorted(subjects)
    path = tmp_path / "folds.csv"
    _write_folds(path, "cmdc", ids, {s: subjects[s]["label"] for s in ids})
    folds = mod.load_folds(path, "cmdc", subjects)
    tasks = mod.build_fold_tasks(subjects, folds, 0)
    assert [t["fold"] for t in tasks] == sorted(t["fold"] for t in tasks)  # grouped by fold
    order = [s["subject_id"] for s in tasks[0]["shots"]]
    for t in tasks:
        shot_ids = [s["subject_id"] for s in t["shots"]]
        held = {s for s in ids if folds[s]["fold"] == t["fold"]}
        assert set(shot_ids) == set(ids) - held and t["target"]["subject_id"] in held
        if t["fold"] == tasks[0]["fold"]:
            assert shot_ids == order  # one shared prefix per fold
    two = mod.build_fold_tasks(subjects, folds, 0, n_shots=2)
    assert all([s["subject_id"] for s in t["shots"]] == [s["subject_id"] for s in full["shots"]][:2]
               for t, full in zip(two, tasks))
    with pytest.raises(ValueError, match="n-shots"):
        mod.build_fold_tasks(subjects, folds, 0, n_shots=9)


def test_load_folds_rejects_label_mismatch_and_missing_subjects(tmp_path):
    subjects = _subjects(6)
    ids = sorted(subjects)
    path = tmp_path / "folds.csv"
    labels = {s: subjects[s]["label"] for s in ids}
    _write_folds(path, "d3tec", ids, {**labels, ids[0]: 1 - labels[ids[0]]})
    with pytest.raises(ValueError, match="label differs"):
        mod.load_folds(path, "d3tec", subjects)
    _write_folds(path, "d3tec", ids[:-1], labels)
    with pytest.raises(ValueError, match="subjects differ"):
        mod.load_folds(path, "d3tec", subjects)


def test_load_harmonized_builds_subject_text_from_natural_units():
    rows = [
        {"dataset": "d3tec", "subject_id": "001", "response_id": "001_p1", "sample_id": "001_p1_s0", "prompt_id": "1",
         "segment_index": "0", "label": "0", "full_response_transcript": "second"},
        {"dataset": "d3tec", "subject_id": "001", "response_id": "001_p0", "sample_id": "001_p0_s0", "prompt_id": "0",
         "segment_index": "0", "label": "0", "full_response_transcript": "first"},
        {"dataset": "d3tec", "subject_id": "001", "response_id": "001_p0", "sample_id": "001_p0_s1", "prompt_id": "0",
         "segment_index": "1", "label": "0", "full_response_transcript": "first"},
    ]
    subj = mod.load_harmonized(rows, "d3tec")
    assert subj["001"]["text"] == "first\nsecond" and subj["001"]["label"] == 0
    with pytest.raises(ValueError, match="Unexpected dataset"):
        mod.load_harmonized(rows, "cmdc")


def test_main_folds_end_to_end_fold_mean_metrics(tmp_path, monkeypatch):
    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: FakeTokenizer())
    manifest = tmp_path / "m.jsonl"
    ids = [f"HC{i:02d}" for i in range(6)]
    with manifest.open("w") as f:
        for i, sid in enumerate(ids):
            f.write(json.dumps({"dataset": "cmdc", "subject_id": sid, "sample_id": f"{sid}_Q1", "question_id": "Q1",
                                "label": int(i % 2 == 0), "transcript": f"words of {sid}"}) + "\n")
    folds = tmp_path / "folds.csv"
    _write_folds(folds, "cmdc", ids, {sid: int(i % 2 == 0) for i, sid in enumerate(ids)})
    FakeGenerator.answers = {sid: '{"explanation": "e", "label": "%s"}' % ("Depressed" if i % 2 == 0 else "Non-depressed")
                             for i, sid in enumerate(ids)}
    FakeGenerator.answers[ids[0]] = '{"explanation": "e", "label": "Non-depressed"}'  # one error in fold 0
    out = tmp_path / "out"
    base = ["--dataset", "cmdc", "--manifest", str(manifest), "--model-dir", str(tmp_path), "--out-dir", str(out),
            "--allow-other-manifest"]
    with pytest.raises(SystemExit, match="needs --protocol folds"):
        mod.main(base, generator_factory=FakeGenerator)
    mod.main(base + ["--protocol", "folds", "--folds-csv", str(folds)], generator_factory=FakeGenerator)
    recs = [json.loads(line) for line in (out / "responses.jsonl").read_text().splitlines()]
    assert all("fold" in r and r["subject_id"] not in r["example_subjects"] for r in recs)
    m = json.loads((out / "metrics.json").read_text())
    assert m["n_folds"] == 3 and m["complete"]
    per = [m["per_fold"][k]["macro_f1"] for k in ("0", "1", "2")]
    assert per[1] == per[2] == 1.0 and per[0] < 1.0
    assert m["fold_mean_macro_f1"] == pytest.approx(sum(per) / 3, abs=1e-4)
