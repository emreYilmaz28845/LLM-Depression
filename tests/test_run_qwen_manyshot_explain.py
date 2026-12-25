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


# --------------------------------------------------------------------------- rubric_v1


def _crit(**kw):
    c = {k: 0 for k in ("C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9", "C10", "C11", "C12")}
    c.update(kw)
    return c


def test_rubric_rule_label_follows_the_rubric_decision_rule():
    from experiments.manyshot_qwen_explain import prompt_rubric as pr

    assert pr.rule_label(_crit(C1=3, C2=2, C3=2)) == (1, 7)
    assert pr.rule_label(_crit(C1=2, C4=1, C5=1, C7=1)) == (1, 5)            # 5-6 band, C1 >= 2
    assert pr.rule_label(_crit(C3=2, C2=1, C4=1, C6=1)) == (1, 5)            # 5-6 band, C3 = 2 and C2 >= 1
    assert pr.rule_label(_crit(C4=1, C5=1, C6=2, C7=1, C10=1)) == (0, 6)     # 5-6 band, no condition
    assert pr.rule_label(_crit(C1=1, C6=2, C11=2, C12=-2)) == (0, 3)
    assert pr.rule_label(_crit(C1=2, C6=2, C11=2, C12=-2)) == (1, 6)         # C12 may not subtract when C1 >= 2
    assert pr.rule_label(_crit(C1=4)) == (None, None)                        # out of range
    assert pr.rule_label({"C1": 1}) == (None, None)


def test_rubric_parse_answer_reads_nested_json():
    from experiments.manyshot_qwen_explain import prompt_rubric as pr

    ans = 'text {"criteria_scores": {"C1": 2}, "total": 2, "label": "Non-depressed", "explanation": "e"} end'
    assert pr.parse_answer(ans) == (0, "e", {"C1": 2}, 2)
    assert pr.parse_answer('{"criteria_scores": {}, "label": "maybe"}') == (None, "", None, None)


def test_rubric_prompt_runs_end_to_end_on_daic_and_turkish(tmp_path, monkeypatch):
    import transformers

    from experiments.manyshot_qwen_explain import prompt_rubric as pr

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: FakeTokenizer())
    manifest = tmp_path / "m.jsonl"
    _write_daic_manifest(manifest)
    dep = json.dumps({"criteria_scores": _crit(C1=3, C2=2, C3=2), "total": 7, "label": "Depressed",
                      "explanation": "e"})
    non = json.dumps({"criteria_scores": _crit(C1=1), "total": 1, "label": "Non-depressed", "explanation": "e"})
    FakeGenerator.answers = {"302": dep, "305": dep, "308": non, "311": '{"label": "Non-depressed"}'}
    tasks = mod.build_tasks("daic", mod.load_subjects("daic", manifest), 0, "rubric_v1")
    assert [t["target"]["subject_id"] for t in tasks] == ["302", "305", "308", "311"]
    assert all(t["shots"] == [] for t in tasks)
    system, user = mod.prompt_texts("daic", tasks[0], "rubric_v1")
    assert system.endswith(pr.rubric_text()) and "PHQ-8 >= 10" in system and pr.TURKISH_NOTE not in system
    assert user.startswith("### Participant (score this one)")
    assert pr.TURKISH_NOTE in pr.system_prompt("turkish")
    out = tmp_path / "out"
    mod.main(["--dataset", "daic", "--manifest", str(manifest), "--model-dir", str(tmp_path), "--out-dir", str(out),
              "--allow-other-manifest", "--prompt", "rubric_v1"], generator_factory=FakeGenerator)
    by = {r["subject_id"]: r for r in map(json.loads, (out / "responses.jsonl").read_text().splitlines())}
    assert by["302"]["pred"] == 1 and by["302"]["rule_pred"] == 1 and by["302"]["rule_total"] == 7
    assert by["302"]["label_margin"] == pytest.approx(1.9) and by["302"]["cited_examples"] == []
    assert by["311"]["pred"] == 0 and by["311"]["rule_pred"] is None
    info = json.loads((out / "run_info.json").read_text())
    assert info["prompt_version"] == "rubric_v1" and info["rubric_sha256"] == pr.RUBRIC_SHA256
    m = json.loads((out / "metrics.json").read_text())
    sec = m["rubric_rule_secondary"]
    assert sec["rule_label"]["n_invalid_criteria"] == 1 and sec["rule_vs_generated_label_agree"] == 3
    assert sec["model_total_matches_rule_total"] == 3 and "auroc_rule_total" not in sec
    subj = _subjects(5)
    tt = mod.build_tasks("turkish", subj, 0, "rubric_v1")
    assert len(tt) == 5 and all(t["shots"] == [] for t in tt)


# --------------------------------------------------------------------------- OZY-183 variants


def test_v3_advisor_prompt_bytes_unchanged_by_variant_support():
    # system_prompt_sha256 of the reported 142-shot DAIC run (full_daic, PR #331)
    assert mod.sha256_text(pv.system_prompt("daic")) == \
        "d5267a0824ace5c614a6b2adbef5dab00ef34c015b694a286cd4d310465fcfc9"


def _write_phq_dir(path: Path, scores: dict[str, int]):
    from experiments.manyshot_qwen_explain import ozy183

    path.mkdir()
    for k, name in enumerate(ozy183.SPLIT_FILES):
        col = "PHQ8_Score" if k < 2 else "PHQ_Score"
        with (path / name).open("w") as f:
            f.write(f"Participant_ID,PHQ8_Binary,{col}\n")
            for sid, s in scores.items():
                if int(sid) % 3 == k:  # spread over the three files
                    f.write(f"{sid},{int(s >= 10)},{s}\n")


# manifest: 300+i, split train/val/test by i%3, label i%2==0. PHQ chosen so that some train/val shots are in the band.
PHQ = {"300": 15, "301": 3, "302": 20, "303": 9, "304": 11, "305": 2, "306": 12, "307": 1, "308": 18, "309": 8,
       "310": 22, "311": 4}


def test_ozy183_variants_select_and_label_shots(tmp_path):
    from experiments.manyshot_qwen_explain import ozy183

    manifest, phq = tmp_path / "m.jsonl", tmp_path / "phq"
    _write_daic_manifest(manifest)
    _write_phq_dir(phq, PHQ)
    subj = mod.load_subjects("daic", manifest)
    ozy183.attach_phq(subj, phq)
    base = mod.build_tasks("daic", subj, 0, "v3_advisor")
    excl = mod.build_tasks("daic", subj, 0, "v3_exclude")
    four = mod.build_tasks("daic", subj, 0, "v3_fourclass")
    in_band = {sid for sid, s in PHQ.items() if 8 <= s <= 12}
    assert [s["subject_id"] for s in excl[0]["shots"]] == [s["subject_id"] for s in base[0]["shots"]
                                                           if s["subject_id"] not in in_band]
    assert [s["subject_id"] for s in four[0]["shots"]] == [s["subject_id"] for s in base[0]["shots"]]
    assert [t["target"]["subject_id"] for t in excl] == [t["target"]["subject_id"] for t in base]
    system, user = mod.prompt_texts("daic", four[0], "v3_fourclass")
    assert "Label: Depressed (not confident)" in system and "Label: Non-depressed (confident)" in system
    assert '"confidence": "confident" or "not confident"' in system and "PHQ-8 total is close" in system
    for sid in (t["target"]["subject_id"] for t in four):  # test PHQ never shown
        assert f"words of {sid}\n" not in system  # no test transcript among the shots
    system_x, _ = mod.prompt_texts("daic", excl[0], "v3_exclude")
    assert "(confident)" not in system_x and "were left out" in system_x and '"confidence"' not in system_x
    with pytest.raises(ValueError, match="DAIC only"):
        pv.system_prompt("turkish", "exclude")


def test_parse_confidence():
    assert pv.parse_confidence('{"explanation": "x {y}", "confidence": "Not confident", "label": "Depressed"}') \
        == "not confident"
    assert pv.parse_confidence('{"explanation": "x", "label": "Depressed"}') is None
    assert pv.parse_confidence('{"confidence": "confident", "label": "maybe"}') is None


def test_ozy183_manyshot_and_rubric_end_to_end(tmp_path, monkeypatch):
    import transformers

    from experiments.manyshot_qwen_explain import prompt_rubric as pr

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: FakeTokenizer())
    manifest, phq = tmp_path / "m.jsonl", tmp_path / "phq"
    _write_daic_manifest(manifest)
    _write_phq_dir(phq, PHQ)
    FakeGenerator.answers = {
        "302": '{"explanation": "e", "total": 9, "confidence": "confident", "label": "Depressed"}',
        "305": '{"explanation": "e", "total": 6, "confidence": "not confident", "label": "Depressed"}',
        "308": '{"explanation": "e", "total": 2, "label": "Non-depressed"}',
        "311": '{"explanation": "e", "total": 0, "confidence": "confident", "label": "Non-depressed"}',
    }
    common = ["--dataset", "daic", "--manifest", str(manifest), "--model-dir", str(tmp_path),
              "--allow-other-manifest", "--phq-dir", str(phq)]
    out = tmp_path / "four"
    mod.main(common + ["--out-dir", str(out), "--prompt", "v3_fourclass"], generator_factory=FakeGenerator)
    by = {r["subject_id"]: r for r in map(json.loads, (out / "responses.jsonl").read_text().splitlines())}
    assert by["305"]["confidence"] == "not confident" and by["308"]["confidence"] is None
    assert by["302"]["phq8"] == 20
    m = json.loads((out / "metrics.json").read_text())
    assert m["ozy183_confidence"] == {"missing": 1, "confident": {"n": 2, "correct": 2, "in_band": 0},
                                      "not confident": {"n": 1, "correct": 0, "in_band": 0}}
    info = json.loads((out / "run_info.json").read_text())
    assert info["prompt_version"] == "v3_fourclass" and info["ozy183"]["band_not_confident"] == [8, 12]
    out = tmp_path / "rub"
    mod.main(common + ["--out-dir", str(out), "--prompt", "rubric_v2_exclude"], generator_factory=FakeGenerator)
    info = json.loads((out / "run_info.json").read_text())
    assert info["rubric_sha256"] == pr.RUBRICS["rubric_v2_exclude"][1]
    assert info["system_prompt"].endswith(pr.rubric_text("rubric_v2_exclude"))
    m = json.loads((out / "metrics.json").read_text())
    assert "rubric_rule_secondary" not in m and m["auroc_model_total"] == 0.75 and "ozy183_confidence" not in m
    rec = json.loads((out / "responses.jsonl").read_text().splitlines()[0])
    assert rec["rule_pred"] is None and rec["model_total"] == 9
    tasks = mod.build_tasks("daic", mod.load_subjects("daic", manifest), 0, "rubric_v2_fourclass", "traindev")
    assert len(tasks) == 8 and all(t["shots"] == [] for t in tasks)
    with pytest.raises(ValueError, match="DAIC only"):
        mod.build_tasks("turkish", _subjects(3), 0, "rubric_v2_exclude")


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


def test_main_daic_cv_folds_manyshot_fourclass_and_zero_shot(tmp_path, monkeypatch):
    """DAIC 5-fold CV over all subjects (2026-12-07): one prefix per fold, 4-class prompt allowed, 0 shots allowed."""
    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: FakeTokenizer())
    manifest, phq, folds = tmp_path / "m.jsonl", tmp_path / "phq", tmp_path / "folds.csv"
    _write_daic_manifest(manifest)
    _write_phq_dir(phq, PHQ)
    ids = [str(300 + i) for i in range(12)]
    _write_folds(folds, "daic", ids, {s: int((int(s) - 300) % 2 == 0) for s in ids})
    FakeGenerator.answers = {s: '{"explanation": "e", "confidence": "confident", "label": "Depressed"}' for s in ids}
    base = ["--dataset", "daic", "--manifest", str(manifest), "--model-dir", str(tmp_path), "--allow-other-manifest",
            "--protocol", "folds", "--folds-csv", str(folds), "--phq-dir", str(phq)]
    runs = (("ms", []), ("four", ["--prompt", "v3_fourclass"]), ("zero", ["--n-shots", "0"]),
            ("ms_cap", ["--n-shots", "5"]), ("four_cap", ["--prompt", "v3_fourclass", "--n-shots", "5"]))
    n_ex = {"zero": 0, "ms_cap": 5, "four_cap": 5}
    for name, extra in runs:
        out = tmp_path / name
        mod.main(base + ["--out-dir", str(out)] + extra, generator_factory=FakeGenerator)
        recs = [json.loads(line) for line in (out / "responses.jsonl").read_text().splitlines()]
        assert sorted(r["subject_id"] for r in recs) == ids  # every subject is a target once (CV over all)
        assert all(r["subject_id"] not in r["example_subjects"] for r in recs)
        assert all(len(r["example_subjects"]) == n_ex.get(name, 8) for r in recs)
        assert json.loads((out / "metrics.json").read_text())["n_folds"] == 3
    with pytest.raises(SystemExit, match="v3_fourclass \\(DAIC CV"):
        mod.main(base + ["--out-dir", str(tmp_path / "bad"), "--prompt", "v3_exclude"], generator_factory=FakeGenerator)
    with pytest.raises(SystemExit, match="--n-shots needs"):
        mod.main(base + ["--out-dir", str(tmp_path / "bad0"), "--prompt", "v3_fourclass", "--n-shots", "0"],
                 generator_factory=FakeGenerator)


def test_main_turkish_folds_fourclass_uses_bdi_band(tmp_path, monkeypatch):
    """Turkish 4-class (2026-12-08): BDI-II 15-19 = not confident, same +-2 points around the cut-off as DAIC."""
    import transformers

    from experiments.manyshot_qwen_explain import ozy183

    assert [ozy183.confident(b, "turkish") for b in (14, 15, 17, 19, 20)] == [True, False, False, False, True]
    assert [ozy183.confident(p) for p in (7, 8, 12, 13)] == [True, False, False, True]  # DAIC unchanged
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: FakeTokenizer())
    scores = {"t0": 5.0, "t1": 15.0, "t2": 17.0, "t3": 19.0, "t4": 25.0, "t5": 30.0}
    manifest = tmp_path / "m.jsonl"
    with manifest.open("w") as f:
        for sid, score in scores.items():
            for cond in ("pos_only_t17", "negative_only_t17"):
                f.write(json.dumps({"dataset": "turkish", "subject_id": sid, "dataset_variant": cond,
                                    "sample_id": f"{sid}_{cond}_1", "chunk_id": "1", "question_id": "",
                                    "audio_path": f"/a/{sid}/{cond}/1.wav", "transcript": f"words of {sid}",
                                    "label": int(score >= 17), "score": score}) + "\n")
    folds = tmp_path / "folds.csv"
    ids = sorted(scores)
    _write_folds(folds, "turkish", ids, {s: int(scores[s] >= 17) for s in ids})
    FakeGenerator.answers = {s: '{"explanation": "e", "confidence": "not confident", "label": "Depressed"}'
                             for s in ids}
    out = tmp_path / "four"
    mod.main(["--dataset", "turkish", "--manifest", str(manifest), "--model-dir", str(tmp_path),
              "--allow-other-manifest", "--protocol", "folds", "--folds-csv", str(folds), "--out-dir", str(out),
              "--prompt", "v3_fourclass"], generator_factory=FakeGenerator)
    recs = [json.loads(line) for line in (out / "responses.jsonl").read_text().splitlines()]
    assert sorted(r["subject_id"] for r in recs) == ids
    assert all(r["confidence"] == "not confident" and r["bdi"] == scores[r["subject_id"]] for r in recs)
    assert all("phq8" not in r and r["subject_id"] not in r["example_subjects"] for r in recs)
    info = json.loads((out / "run_info.json").read_text())
    assert info["ozy183"]["band_not_confident"] == [15, 19] and info["ozy183"]["band_scale"] == "BDI-II"
    assert "BDI-II total is close to the cut-off (15 to 19)" in info["system_prompt"]
    assert "PHQ-8" not in info["system_prompt"]
    metrics = json.loads((out / "metrics.json").read_text())
    assert "in_band" in json.dumps(metrics)
    subs = {s: {"subject_id": s, "label": int(v >= 17), "text": "x", "score": v, "bdi": v} for s, v in scores.items()}
    tasks = mod.build_fold_tasks(subs, mod.load_folds(folds, "turkish", subs), 0)
    sys_text = mod.prompt_texts("turkish", tasks[0], "v3_fourclass")[0]
    for s in tasks[0]["shots"]:
        want = "not confident" if 15 <= s["bdi"] <= 19 else "confident"
        assert f"Label: {'Depressed' if s['bdi'] >= 17 else 'Non-depressed'} ({want})" in sys_text
    with pytest.raises(SystemExit, match="only v3_fourclass"):
        mod.main(["--dataset", "turkish", "--manifest", str(manifest), "--model-dir", str(tmp_path),
                  "--allow-other-manifest", "--protocol", "folds", "--folds-csv", str(folds),
                  "--out-dir", str(tmp_path / "bad"), "--prompt", "v3_exclude"], generator_factory=FakeGenerator)


def test_main_daic_cv_rubric_kimi_uses_the_target_fold_rubric(tmp_path, monkeypatch):
    """Kimi rubric (2026-12-09): each CV target gets its own fold's rubric, no examples; criteria are summed in code."""
    import transformers

    from experiments.manyshot_qwen_explain import prompt_rubric

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: FakeTokenizer())
    manifest, folds = tmp_path / "m.jsonl", tmp_path / "folds.csv"
    _write_daic_manifest(manifest)
    ids = [str(300 + i) for i in range(12)]
    _write_folds(folds, "daic", ids, {s: int((int(s) - 300) % 2 == 0) for s in ids})
    FakeGenerator.answers = {s: '{"criteria_scores": {"A": 2, "B": 3}, "total": 5, "label": "Depressed", '
                                '"explanation": "e"}' for s in ids}
    base = ["--dataset", "daic", "--manifest", str(manifest), "--model-dir", str(tmp_path), "--allow-other-manifest",
            "--protocol", "folds", "--folds-csv", str(folds), "--prompt", "rubric_kimi"]
    out = tmp_path / "kimi"
    mod.main(base + ["--out-dir", str(out)], generator_factory=FakeGenerator)
    recs = [json.loads(line) for line in (out / "responses.jsonl").read_text().splitlines()]
    assert sorted(r["subject_id"] for r in recs) == ids
    assert all(r["example_subjects"] == [] and r["criteria_sum"] == 5 and r["pred"] == 1 for r in recs)
    info = json.loads((out / "run_info.json").read_text())
    assert info["prefix_sha256_unique"] == 3  # one rubric (prefix) per fold
    assert "fold0.md" not in info["system_prompt"] and prompt_rubric.rubric_text("rubric_kimi", 0) in info["system_prompt"]
    assert json.loads((out / "metrics.json").read_text())["n_folds"] == 3
    assert prompt_rubric.criteria_sum({"a": 1, "b": -1}) is None
    with pytest.raises(ValueError, match="not pinned"):
        prompt_rubric.rubric_text("rubric_kimi", 7)
    with pytest.raises(ValueError, match="Turkish needs the target's CV fold"):
        prompt_rubric.rubric_text("rubric_kimi", None, "turkish")


def test_main_rubric_kimi_daic_test_and_turkish_folds(tmp_path, monkeypatch):
    """Kimi rubrics (2026-12-09): DAIC official test gets the train+dev rubric; a Turkish target its fold's rubric,
    without the 'written for English' note."""
    import hashlib

    import transformers

    from experiments.manyshot_qwen_explain import prompt_rubric as pr

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: FakeTokenizer())
    rdir = tmp_path / "rubrics"
    rdir.mkdir()
    pins = {}
    for key in ["traindev"] + [f"tr_fold{k}" for k in range(3)]:
        text = f"# rubric {key}\nTotal >= 3: Depressed."
        (rdir / f"{key}.md").write_text(text)
        pins[key] = hashlib.sha256(text.encode()).hexdigest()
    monkeypatch.setattr(pr, "KIMI_DIR", rdir)
    monkeypatch.setattr(pr, "KIMI_RUBRICS", pins)
    answer = '{"criteria_scores": {"A": 1, "B": 3}, "total": 4, "label": "Depressed", "explanation": "e"}'

    manifest = tmp_path / "d.jsonl"
    _write_daic_manifest(manifest)
    out = tmp_path / "daic"
    FakeGenerator.answers = {str(300 + i): answer for i in range(12)}
    mod.main(["--dataset", "daic", "--manifest", str(manifest), "--model-dir", str(tmp_path),
              "--allow-other-manifest", "--prompt", "rubric_kimi", "--out-dir", str(out)],
             generator_factory=FakeGenerator)
    info = json.loads((out / "run_info.json").read_text())
    assert "rubric traindev" in info["system_prompt"] and info["prefix_sha256_unique"] == 1
    assert "train+dev" in info["protocol"]
    recs = [json.loads(line) for line in (out / "responses.jsonl").read_text().splitlines()]
    assert len(recs) == info["n_targets"] > 0 and all(r["criteria_sum"] == 4 for r in recs)

    scores = {"t0": 5.0, "t1": 15.0, "t2": 17.0, "t3": 19.0, "t4": 25.0, "t5": 30.0}
    tman = tmp_path / "t.jsonl"
    with tman.open("w") as f:
        for sid, score in scores.items():
            for cond in ("pos_only_t17", "negative_only_t17"):
                f.write(json.dumps({"dataset": "turkish", "subject_id": sid, "dataset_variant": cond,
                                    "sample_id": f"{sid}_{cond}_1", "chunk_id": "1", "question_id": "",
                                    "audio_path": f"/a/{sid}/{cond}/1.wav", "transcript": f"words of {sid}",
                                    "label": int(score >= 17), "score": score}) + "\n")
    folds = tmp_path / "folds.csv"
    ids = sorted(scores)
    _write_folds(folds, "turkish", ids, {s: int(scores[s] >= 17) for s in ids})
    FakeGenerator.answers = {s: answer for s in ids}
    tout = tmp_path / "tr"
    tbase = ["--dataset", "turkish", "--manifest", str(tman), "--model-dir", str(tmp_path), "--allow-other-manifest"]
    mod.main(tbase + ["--protocol", "folds", "--folds-csv", str(folds), "--prompt", "rubric_kimi",
                      "--out-dir", str(tout)], generator_factory=FakeGenerator)
    info = json.loads((tout / "run_info.json").read_text())
    assert info["prefix_sha256_unique"] == 3 and pr.TURKISH_NOTE not in info["system_prompt"]
    assert "rubric tr_fold0" in info["system_prompt"]
    recs = [json.loads(line) for line in (tout / "responses.jsonl").read_text().splitlines()]
    assert sorted(r["subject_id"] for r in recs) == ids and all(r["criteria_sum"] == 4 for r in recs)
    with pytest.raises(ValueError, match="Turkish needs --protocol folds"):
        mod.main(tbase + ["--prompt", "rubric_kimi", "--out-dir", str(tmp_path / "bad")],
                 generator_factory=FakeGenerator)
    assert pr.TURKISH_NOTE in pr.system_prompt("turkish")  # the Opus rubric keeps its note


# --------------------------------------------------------------------------- reject option (C1)


def test_reject_prompt_keeps_v3_text_and_adds_only_the_third_label():
    shots = [{"label": 1, "text": "a"}, {"label": 0, "text": "b"}]
    rej, base = pv.system_with_shots_reject("daic", shots), pv.system_with_shots("daic", shots)
    assert pv.REJECT_RULE in rej and '"Can\'t tell"' in rej
    assert rej.replace(" or \"Can't tell\"", "").replace("\n" + pv.REJECT_RULE, "") == base
    zs = pv.system_with_shots_reject("daic", [])
    assert zs.replace(" or \"Can't tell\"", "").replace("\n" + pv.REJECT_RULE, "") == pv.system_prompt_zeroshot("daic")
    assert "8" not in pv.REJECT_RULE and "cut-off" not in pv.REJECT_RULE  # neutral: no band hint


def test_parse_answer_reject():
    assert pv.parse_answer_reject('{"explanation": "x", "label": "Can\'t tell"}') == (None, "x", True)
    assert pv.parse_answer_reject('{"explanation": "x", "label": "Can’t tell"}') == (None, "x", True)
    assert pv.parse_answer_reject('{"explanation": "y", "label": "Non-depressed"}') == (0, "y", False)
    assert pv.parse_answer_reject("no json") == (None, "", False)


class RejectGenerator(FakeGenerator):
    def candidate_scores(self, cache, context, candidates):
        assert len(candidates) == 3
        return [-1.0, -1.0, -0.2][:len(candidates)]


def test_reject_end_to_end_metrics_and_summed_logprob(tmp_path, monkeypatch):
    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: FakeTokenizer())
    manifest, phq = tmp_path / "m.jsonl", tmp_path / "phq"
    _write_daic_manifest(manifest)
    _write_phq_dir(phq, PHQ)
    RejectGenerator.answers = {
        "302": '{"explanation": "e", "label": "Depressed"}',
        "305": '{"explanation": "e", "label": "Can\'t tell"}',
        "308": '{"explanation": "e", "label": "Non-depressed"}',
        "311": '{"explanation": "e", "label": "Non-depressed"}',
    }
    out = tmp_path / "rej"
    mod.main(["--dataset", "daic", "--manifest", str(manifest), "--model-dir", str(tmp_path), "--allow-other-manifest",
              "--phq-dir", str(phq), "--out-dir", str(out), "--prompt", "v3_reject"], generator_factory=RejectGenerator)
    by = {r["subject_id"]: r for r in map(json.loads, (out / "responses.jsonl").read_text().splitlines())}
    assert by["305"]["abstained"] and by["305"]["pred"] is None and by["305"]["pred_text"] == "Can't tell"
    # FakeTokenizer: one token per char -> sum = mean x len("Depressed")=9, len("Non-depressed")=13
    assert by["302"]["label_logprob_sum"] == {"Depressed": -9.0, "Non-depressed": -13.0, "Can't tell": -2.0}
    m = json.loads((out / "metrics.json").read_text())
    r = m["reject"]
    assert r["n_abstained"] == 1 and r["coverage"] == 0.75
    assert r["decided"]["n_subjects"] == 3 and r["decided"]["confusion"] == {"tp": 1, "fn": 1, "fp": 0, "tn": 1}
    # 305 (label 0) forced by summed log-prob: Depressed -9 > Non-depressed -13 -> 1 (wrong)
    assert r["forced_full_coverage"]["confusion"] == {"tp": 1, "fn": 1, "fp": 1, "tn": 1}
    assert r["band"] == {"range": [8, 12], "n_in_band": 0, "abstained_in_band": 0, "abstained_out_of_band": 1}
    assert m["invalid"] == 1  # strict top-level: abstention counts as wrong
    info = json.loads((out / "run_info.json").read_text())
    assert info["prompt_version"] == "v3_reject" and pv.REJECT_RULE in info["system_prompt"]
    out0 = tmp_path / "rej0"
    mod.main(["--dataset", "daic", "--manifest", str(manifest), "--model-dir", str(tmp_path), "--allow-other-manifest",
              "--phq-dir", str(phq), "--out-dir", str(out0), "--prompt", "v3_reject", "--n-shots", "0"],
             generator_factory=RejectGenerator)
    info = json.loads((out0 / "run_info.json").read_text())
    assert info["prompt_version"] == "v3_reject_zeroshot" and "LABELLED EXAMPLES" not in info["system_prompt"]


def test_reject_label_first_prompt_differs_only_in_format_and_cost():
    shots = [{"label": 1, "text": "a"}, {"label": 0, "text": "b"}]
    lf, base = pv.system_with_shots_reject("daic", shots, True), pv.system_with_shots_reject("daic", shots)
    assert lf.replace(pv.REJECT_FORMAT_LF, "X") == base.replace(pv.REJECT_FORMAT, "X")
    assert pv.REJECT_COST in lf and '{"label": ' in lf and "with the label first" in lf
    assert pv.system_with_shots_reject("daic", [], True).endswith(pv.REJECT_COST)
    for t in (pv.REJECT_RULE, pv.REJECT_COST):
        assert not any(w in t for w in ("8", "12", "cut-off", "borderline", "PHQ"))
    assert pv.parse_answer_reject('{"label": "Can\'t tell", "explanation": "x"}') == (None, "x", True)


def test_reject_label_first_end_to_end_scores_at_the_label(tmp_path, monkeypatch):
    import transformers

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: FakeTokenizer())
    manifest, phq = tmp_path / "m.jsonl", tmp_path / "phq"
    _write_daic_manifest(manifest)
    _write_phq_dir(phq, PHQ)
    RejectGenerator.answers = {
        "302": '{"label": "Depressed", "explanation": "e"}',
        "305": '{"label": "Can\'t tell", "explanation": "e"}',
        "308": '{"label": "Non-depressed", "explanation": "e"}',
        "311": '{"label": "Non-depressed", "explanation": "e"}',
    }
    out = tmp_path / "lf"
    mod.main(["--dataset", "daic", "--manifest", str(manifest), "--model-dir", str(tmp_path), "--allow-other-manifest",
              "--phq-dir", str(phq), "--out-dir", str(out), "--prompt", "v3_reject_lf", "--n-shots", "0"],
             generator_factory=RejectGenerator)
    by = {r["subject_id"]: r for r in map(json.loads, (out / "responses.jsonl").read_text().splitlines())}
    assert by["305"]["abstained"] and by["302"]["label_logprob_sum"]["Can't tell"] == -2.0
    info = json.loads((out / "run_info.json").read_text())
    assert info["prompt_version"] == "v3_reject_lf_zeroshot" and pv.REJECT_COST in info["system_prompt"]
    assert json.loads((out / "metrics.json").read_text())["reject"]["n_abstained"] == 1


def test_reject_v2_prompt_is_v3_reject_plus_cost_and_encouragement():
    for n in (0, 3):
        v1 = pv.system_prompt_reject("daic", n)
        v2 = pv.system_prompt_reject("daic", n, v2=True)
        assert v2 == v1.replace(pv.REJECT_RULE, pv.REJECT_RULE + " " + pv.REJECT_COST + " " + pv.REJECT_ENCOURAGE)
        assert v2.index('"explanation"') < v2.index('"label"')  # explanation first, unlike v3_reject_lf
        assert "8" not in pv.REJECT_ENCOURAGE and "cut-off" not in v2  # no band or threshold hint
    with pytest.raises(ValueError):
        pv.system_prompt_reject("daic", 0, label_first=True, v2=True)
    assert mod.REJECT_PROMPTS[-1] == "v3_reject_v2" and "v3_reject_v2" in mod.PROMPTS


def test_parse_answer_reject_tolerates_a_trailing_comma():
    assert pv.parse_answer_reject('{\n"label": "Non-depressed",\n"explanation": "x",\n}') == (0, "x", False)
    assert pv.parse_answer('{\n"explanation": "x",\n"label": "Non-depressed",\n}') == (None, "")  # binary unchanged


# --------------------------------------------------------------------------- PHQ-8 Yes/No items


def test_yesno_prompt_is_the_v4_prompt_with_only_the_scale_changed():
    from experiments.manyshot_claude import run_claude_manyshot as claude
    from experiments.manyshot_qwen_explain import prompt_phq8_yesno as yn

    v4, y = claude.SYSTEM_PROMPT_ZEROSHOT_V4, yn.SYSTEM_PROMPT_YESNO
    head = v4.split("Score each item")[0]
    assert y.startswith(head) and v4.split("\n\nItems:\n")[1].split("\n\n")[0] == y.split("\n\nItems:\n")[1].split("\n\n")[0]
    assert "more than half the days" in y and "0 = not at all" not in y
    assert yn.parse_yesno_answer('{"items": ["Yes","yes","Yes","Yes","Yes","No","No","No"], "explanation": "x",}') \
        == (1, "x", [1, 1, 1, 1, 1, 0, 0, 0])
    assert yn.parse_yesno_answer('{"items": ["Yes","Yes","Yes","Yes","No","No","No","No"], "explanation": "x"}')[0] == 0
    assert yn.parse_yesno_answer('{"items": ["Yes","maybe","No","No","No","No","No","No"]}') == (None, "", None)


def test_yesno_end_to_end(tmp_path, monkeypatch):
    import transformers

    from experiments.manyshot_qwen_explain import prompt_phq8_yesno as yn

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: FakeTokenizer())
    manifest = tmp_path / "m.jsonl"
    _write_daic_manifest(manifest)
    FakeGenerator.answers = {
        "302": '{"items": ["Yes","Yes","Yes","Yes","Yes","No","No","No"], "explanation": "e"}',
        "305": '{"items": ["Yes","No","No","No","No","No","No","No"], "explanation": "e"}',
        "308": '{"items": ["Yes","Yes","Yes","Yes","Yes","Yes","No","No"], "explanation": "e"}',
        "311": '{"items": ["No","No","No","No","No","No","No","No"], "explanation": "e"}',
    }
    out = tmp_path / "yn"
    mod.main(["--dataset", "daic", "--manifest", str(manifest), "--model-dir", str(tmp_path), "--out-dir", str(out),
              "--allow-other-manifest", "--prompt", "zeroshot_phq8_yesno"], generator_factory=FakeGenerator)
    by = {r["subject_id"]: r for r in map(json.loads, (out / "responses.jsonl").read_text().splitlines())}
    assert by["302"]["pred"] == 1 and by["302"]["phq8_total"] == 5 and by["305"]["pred"] == 0
    info = json.loads((out / "run_info.json").read_text())
    assert info["prompt_version"] == "zeroshot_phq8_yesno" and info["system_prompt"] == yn.SYSTEM_PROMPT_YESNO
    m = json.loads((out / "metrics.json").read_text())
    assert m["n_phq8_total_missing"] == 0 and "auroc_phq8_total" in m


def test_phq8_items_on_turkish_zero_shot_all_participants(tmp_path, monkeypatch):
    """2026-12-12: the eight PHQ-8 items (0-3 and Yes/No) on Turkish; only the head changes, DAIC text unchanged."""
    import transformers

    from experiments.manyshot_claude import run_claude_manyshot as claude
    from experiments.manyshot_qwen_explain import prompt_phq8_yesno as yn

    assert yn.phq8_system_prompt("daic", False) == claude.SYSTEM_PROMPT_ZEROSHOT_V4
    assert yn.phq8_system_prompt("daic", True) == yn.SYSTEM_PROMPT_YESNO
    for yesno in (False, True):
        tr = yn.phq8_system_prompt("turkish", yesno)
        assert tr.startswith(yn.TURKISH_HEAD) and "BDI >= 17" in tr and "DAIC" not in tr
        assert tr[len(yn.TURKISH_HEAD):] == yn.phq8_system_prompt("daic", yesno)[len(claude._ZS_HEAD):]
    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: FakeTokenizer())
    scores = {"t0": 5.0, "t1": 15.0, "t2": 17.0, "t3": 30.0}
    manifest = tmp_path / "m.jsonl"
    with manifest.open("w") as f:
        for sid, score in scores.items():
            for cond in ("pos_only_t17", "negative_only_t17"):
                f.write(json.dumps({"dataset": "turkish", "subject_id": sid, "dataset_variant": cond,
                                    "sample_id": f"{sid}_{cond}_1", "chunk_id": "1", "question_id": "",
                                    "audio_path": f"/a/{sid}/{cond}/1.wav", "transcript": f"words of {sid}",
                                    "label": int(score >= 17), "score": score}) + "\n")
    n_yes = {"t0": 0, "t1": 2, "t2": 5, "t3": 7}
    FakeGenerator.answers = {s: json.dumps({"items": ["Yes"] * k + ["No"] * (8 - k), "explanation": "e"})
                             for s, k in n_yes.items()}
    out = tmp_path / "tryn"
    mod.main(["--dataset", "turkish", "--manifest", str(manifest), "--model-dir", str(tmp_path),
              "--allow-other-manifest", "--out-dir", str(out), "--prompt", "zeroshot_phq8_yesno"],
             generator_factory=FakeGenerator)
    by = {r["subject_id"]: r for r in map(json.loads, (out / "responses.jsonl").read_text().splitlines())}
    assert sorted(by) == sorted(scores) and by["t2"]["pred"] == 1 and by["t1"]["pred"] == 0
    m = json.loads((out / "metrics.json").read_text())
    assert m["auroc_phq8_total"] == 1.0 and m["spearman_phq8_total_vs_score"] == 1.0 and m["n_spearman"] == 4
    info = json.loads((out / "run_info.json").read_text())
    assert info["prompt_version"] == "zeroshot_phq8_yesno_turkish" and info["system_prompt"].startswith(yn.TURKISH_HEAD)


def test_kimi_yesno_rubric_parsing_and_pinning(tmp_path, monkeypatch):
    """2026-12-12: Kimi Yes/No rubrics; criteria are "Yes"/"No", the secondary score is the Yes count."""
    import hashlib

    from experiments.manyshot_qwen_explain import prompt_rubric as pr

    text = "# Yes/No rubric\nC1? ...\nDepressed if Yes >= 2.\n"
    (tmp_path / "traindev_yesno.md").write_text(text)
    monkeypatch.setattr(pr, "KIMI_DIR", tmp_path)
    monkeypatch.setattr(pr, "KIMI_YESNO_RUBRICS", {})
    with pytest.raises(ValueError, match="not pinned"):
        pr.system_prompt("daic", "rubric_kimi_yesno")
    monkeypatch.setattr(pr, "KIMI_YESNO_RUBRICS", {"traindev": hashlib.sha256(text.encode()).hexdigest()})
    assert pr.system_prompt("daic", "rubric_kimi_yesno").endswith(text.strip())
    monkeypatch.setattr(pr, "KIMI_YESNO_RUBRICS", {"traindev": "0" * 64})
    with pytest.raises(ValueError, match="sha256"):
        pr.system_prompt("daic", "rubric_kimi_yesno")
    ans = json.dumps({"criteria": {"a": "Yes", "b": "No", "c": "yes"}, "yes_count": 2, "label": "Depressed",
                      "explanation": "e"})
    label, expl, crit, total = pr.parse_answer(ans)
    assert label == 1 and total == 2 and pr.criteria_sum(crit) == 2
    assert pr.criteria_sum({"a": "Yes", "b": "maybe"}) is None and pr.criteria_sum({"a": 2, "b": 1}) == 3
    assert mod.build_tasks("turkish", _subjects(3), 0, "rubric_v1")  # unchanged
    with pytest.raises(ValueError, match="folds"):
        mod.build_tasks("turkish", _subjects(3), 0, "rubric_kimi_yesno")
    monkeypatch.undo()
    for key, digest in pr.KIMI_YESNO_RUBRICS.items():  # the pinned files in the repo
        text = (pr.KIMI_DIR / f"{key}_yesno.md").read_text()
        assert hashlib.sha256(text.encode()).hexdigest() == digest and '"yes_count"' in text


def test_manyshot_phq8_turkish_lopo_and_daic(tmp_path, monkeypatch):
    """2026-12-13: PHQ-8 0-3 items after the v3_advisor examples (same shots and order); label = item sum >= 10."""
    import transformers

    from experiments.manyshot_qwen_explain import prompt_phq8_yesno as yn

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: FakeTokenizer())
    scores = {"t0": 5.0, "t1": 15.0, "t2": 17.0, "t3": 30.0}
    manifest = tmp_path / "m.jsonl"
    with manifest.open("w") as f:
        for sid, score in scores.items():
            for cond in ("pos_only_t17", "negative_only_t17"):
                f.write(json.dumps({"dataset": "turkish", "subject_id": sid, "dataset_variant": cond,
                                    "sample_id": f"{sid}_{cond}_1", "chunk_id": "1", "question_id": "",
                                    "audio_path": f"/a/{sid}/{cond}/1.wav", "transcript": f"words of {sid}",
                                    "label": int(score >= 17), "score": score}) + "\n")
    totals = {"t0": 2, "t1": 9, "t2": 10, "t3": 20}
    FakeGenerator.answers = {s: json.dumps({"items": [k // 8 + (i < k % 8) for i in range(8)], "explanation": "e"})
                             for s, k in totals.items()}
    out = tmp_path / "ms"
    mod.main(["--dataset", "turkish", "--manifest", str(manifest), "--model-dir", str(tmp_path),
              "--allow-other-manifest", "--out-dir", str(out), "--prompt", "manyshot_phq8"],
             generator_factory=FakeGenerator)
    by = {r["subject_id"]: r for r in map(json.loads, (out / "responses.jsonl").read_text().splitlines())}
    assert {s: by[s]["phq8_total"] for s in by} == totals
    assert [by[s]["pred"] for s in sorted(by)] == [0, 0, 1, 1]
    assert all(len(r["example_subjects"]) == 3 and s not in r["example_subjects"] for s, r in by.items())
    info = json.loads((out / "run_info.json").read_text())
    assert info["prompt_version"] == "manyshot_phq8" and info["n_shots"] == {"min": 3, "max": 3}
    # system = Turkish 0-3 prompt + note + the v3 example block
    sysm, _ = mod.prompt_texts("turkish", {"target": {"text": "x"}, "shots": [
        {"subject_id": "a", "text": "ta", "label": 1}]}, "manyshot_phq8")
    assert sysm.startswith(yn.phq8_system_prompt("turkish", False)) and yn.MANYSHOT_NOTE in sysm
    assert sysm.endswith("### Example 1\nTranscript:\nta\nLabel: Depressed")
    m = json.loads((out / "metrics.json").read_text())
    assert m["auroc_phq8_total"] == 1.0
    # Turkish CV (2026-12-13): the LoRA outer folds, shots = the fold's train subjects only, fold-mean headline
    folds = tmp_path / "folds.csv"
    ids = sorted(scores)
    _write_folds(folds, "turkish", ids, {s: int(scores[s] >= 17) for s in ids}, k=2)
    cv = tmp_path / "ms_cv"
    mod.main(["--dataset", "turkish", "--manifest", str(manifest), "--model-dir", str(tmp_path),
              "--allow-other-manifest", "--out-dir", str(cv), "--prompt", "manyshot_phq8",
              "--protocol", "folds", "--folds-csv", str(folds)], generator_factory=FakeGenerator)
    recs = [json.loads(line) for line in (cv / "responses.jsonl").read_text().splitlines()]
    assert {r["subject_id"]: r["phq8_total"] for r in recs} == totals
    for r in recs:  # shots = the other fold only
        assert sorted(r["example_subjects"]) == [s for n, s in enumerate(ids) if n % 2 != r["fold"]]
    m = json.loads((cv / "metrics.json").read_text())
    assert m["n_folds"] == 2 and m["complete"] and m["fold_mean_macro_f1"] == 1.0 and m["auroc_phq8_total"] == 1.0
    info = json.loads((cv / "run_info.json").read_text())
    assert info["protocol"].startswith("LoRA outer folds") and info["prompt_version"] == "manyshot_phq8"


def test_v3_decide_prompt_is_v3_without_explanation():
    from experiments.manyshot_qwen_explain import prompt_v3 as p
    for d in ("daic", "turkish"):
        z = p.system_prompt_decide(d, 0)
        assert "xplain" not in z and p.DECIDE_FORMAT in z
        assert z.split("\n\n")[0] == p.system_prompt_zeroshot(d).split("\n\n")[0]
        m = p.system_with_shots_decide(d, [{"text": "t", "label": 0}])
        assert "xplain" not in m and "Label: Non-depressed" in m
        assert m.split("\n\n")[:2] == p.system_prompt(d).split("\n\n")[:2]
    assert p.parse_answer('{"label": "Non-depressed"}') == (0, "")


def test_phq8_total_direct_zeroshot_and_manyshot(tmp_path, monkeypatch):
    """2026-12-22: direct PHQ-8 total (0-24) twin of zeroshot_phq8 / manyshot_phq8; label = total >= 10."""
    import transformers

    from experiments.manyshot_qwen_explain import prompt_phq8_yesno as yn

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: FakeTokenizer())
    # Parser edge cases: valid int/str, boundary 9 vs 10, out-of-range, bool, float, invalid JSON
    assert yn.parse_total_answer('{"phq8_total": 9, "explanation": "mild"}') == (0, "mild", 9)
    assert yn.parse_total_answer('{"phq8_total": 10, "explanation": "mod",}') == (1, "mod", 10)
    assert yn.parse_total_answer('{"phq8_total": "24", "explanation": "max"}') == (1, "max", 24)
    assert yn.parse_total_answer('{"phq8_total": 0, "explanation": "zero"}') == (0, "zero", 0)
    assert yn.parse_total_answer('{"phq8_total": 25, "explanation": "bad"}') == (None, "", None)
    assert yn.parse_total_answer('{"phq8_total": -1, "explanation": "bad"}') == (None, "", None)
    assert yn.parse_total_answer('{"phq8_total": true, "explanation": "bad"}') == (None, "", None)
    assert yn.parse_total_answer('{"phq8_total": 10.5, "explanation": "bad"}') == (None, "", None)

    manifest = tmp_path / "daic.jsonl"
    rows = [
        {"subject_id": "101", "split_original": "train", "label": 0, "full_participant_transcript": "words of 101"},
        {"subject_id": "102", "split_original": "val", "label": 1, "full_participant_transcript": "words of 102"},
        {"subject_id": "201", "split_original": "test", "label": 0, "full_participant_transcript": "words of 201"},
        {"subject_id": "202", "split_original": "test", "label": 1, "full_participant_transcript": "words of 202"},
    ]
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    FakeGenerator.answers = {
        "201": json.dumps({"phq8_total": 4, "explanation": "low symptoms"}),
        "202": json.dumps({"phq8_total": 16, "explanation": "high symptoms"}),
    }

    # Zero-shot direct total
    zs_out = tmp_path / "zs_total"
    mod.main(["--dataset", "daic", "--manifest", str(manifest), "--model-dir", str(tmp_path),
              "--allow-other-manifest", "--out-dir", str(zs_out), "--prompt", "zeroshot_phq8_total"],
             generator_factory=FakeGenerator)
    zs_recs = {r["subject_id"]: r for r in map(json.loads, (zs_out / "responses.jsonl").read_text().splitlines())}
    assert {s: (r["phq8_total"], r["pred"]) for s, r in zs_recs.items()} == {"201": (4, 0), "202": (16, 1)}
    assert all("phq8_items" not in r for r in zs_recs.values())
    zs_info = json.loads((zs_out / "run_info.json").read_text())
    assert zs_info["prompt_version"] == "zeroshot_phq8_total" and zs_info["n_shots"] == {"min": 0, "max": 0}
    assert json.loads((zs_out / "metrics.json").read_text())["auroc_phq8_total"] == 1.0

    # Many-shot direct total (shares one prefix across DAIC test targets)
    ms_out = tmp_path / "ms_total"
    mod.main(["--dataset", "daic", "--manifest", str(manifest), "--model-dir", str(tmp_path),
              "--allow-other-manifest", "--out-dir", str(ms_out), "--prompt", "manyshot_phq8_total",
              "--shot-seed", "0"],
             generator_factory=FakeGenerator)
    ms_recs = {r["subject_id"]: r for r in map(json.loads, (ms_out / "responses.jsonl").read_text().splitlines())}
    assert {s: (r["phq8_total"], r["pred"]) for s, r in ms_recs.items()} == {"201": (4, 0), "202": (16, 1)}
    ms_info = json.loads((ms_out / "run_info.json").read_text())
    assert ms_info["prompt_version"] == "manyshot_phq8_total"
    assert ms_info["n_shots"] == {"min": 2, "max": 2} and ms_info["prefix_sha256_unique"] == 1
    assert set(ms_info["example_subjects"]) == {"101", "102"}
    assert json.loads((ms_out / "metrics.json").read_text())["auroc_phq8_total"] == 1.0
    sysm, _ = mod.prompt_texts("daic", {"target": {"text": "x"}, "shots": [
        {"subject_id": "101", "text": "ta", "label": 1}]}, "manyshot_phq8_total")
    assert sysm.startswith(yn.phq8_total_system_prompt("daic")) and yn.MANYSHOT_TOTAL_NOTE in sysm
    assert "Items:" not in sysm and sysm.endswith("### Example 1\nTranscript:\nta\nLabel: Depressed")


def test_phq8_total_direct_turkish_zeroshot_and_folds(tmp_path, monkeypatch):
    """Todo #44 (2026-12-24): Turkish direct PHQ-8 total (0-24) zero-shot and 5-fold many-shot."""
    import transformers

    from experiments.manyshot_qwen_explain import prompt_phq8_yesno as yn

    monkeypatch.setattr(transformers.AutoTokenizer, "from_pretrained", lambda *a, **k: FakeTokenizer())
    manifest = tmp_path / "turkish.jsonl"
    rows = []
    # 4 subjects across 2 folds; BDI >= 17 is the canonical Turkish ground-truth label
    specs = [("t1", 5.0, 0), ("t2", 25.0, 0), ("t3", 10.0, 1), ("t4", 30.0, 1)]
    for sid, bdi, _ in specs:
        for cond in ("pos_only_t17", "negative_only_t17"):
            rows.append({
                "dataset": "turkish", "subject_id": sid, "dataset_variant": cond,
                "sample_id": f"{sid}_{cond}_1", "chunk_id": "1", "question_id": "",
                "audio_path": f"/a/{sid}_{cond}.wav", "transcript": f"words of {sid}",
                "label": int(bdi >= 17), "score": bdi,
            })
    manifest.write_text("\n".join(json.dumps(r) for r in rows) + "\n")

    folds_csv = tmp_path / "folds.csv"
    fold_lines = ["dataset,fold,role,subject_id,label"]
    for f in (0, 1):
        for sid, bdi, sf in specs:
            role = "test" if sf == f else "train"
            fold_lines.append(f"turkish,{f},{role},{sid},{int(bdi >= 17)}")
    folds_csv.write_text("\n".join(fold_lines) + "\n")

    FakeGenerator.answers = {
        "t1": json.dumps({"phq8_total": 4, "explanation": "mild"}),
        "t2": json.dumps({"phq8_total": 14, "explanation": "moderate"}),
        "t3": json.dumps({"phq8_total": 6, "explanation": "low"}),
        "t4": json.dumps({"phq8_total": 18, "explanation": "high"}),
    }

    # Zero-shot direct total on Turkish
    zs_out = tmp_path / "tr_zs_total"
    mod.main(["--dataset", "turkish", "--manifest", str(manifest), "--model-dir", str(tmp_path),
              "--allow-other-manifest", "--out-dir", str(zs_out), "--prompt", "zeroshot_phq8_total"],
             generator_factory=FakeGenerator)
    zs_info = json.loads((zs_out / "run_info.json").read_text())
    assert zs_info["prompt_version"] == "zeroshot_phq8_total"
    assert zs_info["system_prompt"].startswith(yn.TURKISH_HEAD)
    assert "BDI >= 17" in zs_info["system_prompt"]
    assert zs_info["n_shots"] == {"min": 0, "max": 0}
    zs_m = json.loads((zs_out / "metrics.json").read_text())
    assert zs_m["auroc_phq8_total"] == 1.0 and zs_m["spearman_phq8_total_vs_score"] == 1.0

    # Many-shot direct total on Turkish with --protocol folds (leakage-free)
    ms_out = tmp_path / "tr_ms_total"
    mod.main(["--dataset", "turkish", "--protocol", "folds", "--folds-csv", str(folds_csv),
              "--manifest", str(manifest), "--model-dir", str(tmp_path),
              "--allow-other-manifest", "--out-dir", str(ms_out), "--prompt", "manyshot_phq8_total",
              "--shot-seed", "0"],
             generator_factory=FakeGenerator)
    ms_info = json.loads((ms_out / "run_info.json").read_text())
    assert ms_info["prompt_version"] == "manyshot_phq8_total"
    assert ms_info["system_prompt"].startswith(yn.TURKISH_HEAD)
    assert ms_info["prefix_sha256_unique"] == 2
    assert ms_info["n_shots"] == {"min": 2, "max": 2}
    ms_recs = {r["subject_id"]: r for r in map(json.loads, (ms_out / "responses.jsonl").read_text().splitlines())}
    assert set(ms_recs["t1"]["example_subjects"]) == {"t3", "t4"}
    assert set(ms_recs["t3"]["example_subjects"]) == {"t1", "t2"}
    ms_m = json.loads((ms_out / "metrics.json").read_text())
    assert ms_m["fold_mean_macro_f1"] == 1.0 and ms_m["auroc_phq8_total"] == 1.0
    assert ms_m["spearman_phq8_total_vs_score"] == 1.0
