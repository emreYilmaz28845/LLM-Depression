import pytest

from experiments.papermaxxing import faithfulness_probe as fp
from experiments.manyshot_qwen_explain import run_qwen_manyshot_explain as ms


def test_truncated_prefixes_cut_words_and_keep_layout():
    ans = '{\n"explanation": "a b c d",\n"label": "Depressed"\n}'
    cuts = fp.truncated_prefixes(ans)
    assert [c["n_words"] for c in cuts] == [0, 1, 2, 3, 4]
    assert cuts[0]["text"] == '{\n"explanation": "",\n"label": "'
    assert cuts[2]["text"] == '{\n"explanation": "a b",\n"label": "'
    assert cuts[-1]["text"] == '{\n"explanation": "a b c d",\n"label": "'
    assert fp.truncated_prefixes('{"label": "Depressed", "explanation": "x"}') is None


@pytest.fixture(scope="module")
def tiny():
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    torch.manual_seed(0)
    cfg = transformers.LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                   num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=256)
    model = transformers.LlamaForCausalLM(cfg).eval()
    gen = object.__new__(ms.QwenGenerator)
    gen.torch, gen.model, gen.decoder, gen.head = torch, model, model.model, model.lm_head
    gen.device, gen.chunk = torch.device("cpu"), 5
    return gen


def test_greedy_decode_from_suffix_cache_equals_runner_generate(tiny):
    g = tiny
    prefix, suffix = list(range(1, 20)), [30, 31, 32]
    cache = g.prefill(prefix)
    ref, _ = g.generate(g.copy(cache), suffix, 10, eos=set())
    c, last = fp.feed(g, g.copy(cache), suffix)
    a, _ = fp.decode(g, g.copy(c), last, 10, set(), fp.greedy_pick)
    b, _ = fp.decode(g, c, last, 10, set(), fp.greedy_pick)  # the suffix cache copy was not consumed
    assert a == b == ref


def test_sampler_is_seeded_and_slot_probs_normalise(tiny):
    g = tiny
    c, last = fp.feed(g, g.prefill(list(range(1, 12))), [20])
    draws = [fp.decode(g, g.copy(c), last, 8, set(), fp.make_sampler(g.torch, s, 0.7, 0.8, 20))[0] for s in (1, 1, 2)]
    assert draws[0] == draws[1]
    s = fp.slot_probs(g, last, {1: 5, 0: 9})
    assert 0 < s["label_mass"] <= 1 and s["conf_depressed"] == pytest.approx(s["p_depressed"] / s["label_mass"])
    assert s["slot_pred"] == int(s["p_depressed"] >= s["p_non_depressed"])


class ScriptedGen:
    """Character-level fake for the probe: continues a scripted answer per target; at a label slot after an
    explanation it answers the scripted label, at a slot with an empty explanation always 'N'."""

    answers = {}
    prefills = 0

    def __init__(self, model_dir, chunk):
        import torch
        self.torch = torch

    def prefill(self, ids):
        ScriptedGen.prefills += 1
        return list(ids)

    def copy(self, cache):
        return list(cache)

    def run(self, ids, cache):
        cache = list(cache or []) + list(ids)
        return cache, [list(cache)]

    def logprobs(self, last):
        text = "".join(map(chr, last[-1]))
        gen = text[text.rfind("</think>\n\n") + len("</think>\n\n"):]
        sid = max(self.answers, key=lambda k: text.rfind(f"words of {k}\n"))  # the target comes last
        ans = self.answers[sid]
        if ans.startswith(gen):
            nxt = ans[len(gen)] if len(gen) < len(ans) else "|"
        elif gen.endswith('"explanation": "", "label": "'):
            nxt = "N"
        else:
            nxt = "|"
        row = self.torch.full((1, 256), -20.0)
        row[0, ord(nxt)] = 0.0
        return self.torch.log_softmax(row, -1)


def test_probe_runs_on_cv_folds_with_one_prefill_per_fold(tmp_path):
    from tests.test_run_qwen_manyshot_explain import FakeTokenizer, _write_daic_manifest, _write_folds

    manifest, folds = tmp_path / "m.jsonl", tmp_path / "folds.csv"
    _write_daic_manifest(manifest)
    ids = [str(300 + i) for i in range(12)]
    labels = {s: int((int(s) - 300) % 2 == 0) for s in ids}
    _write_folds(folds, "daic", ids, labels)
    ScriptedGen.answers = {s: '{"explanation": "a b c", "label": "%s"}' % ("Depressed" if labels[s] else "Non-depressed")
                           for s in ids}
    ScriptedGen.prefills = 0
    out = tmp_path / "out"
    fp.main(["--manifest", str(manifest), "--model-dir", str(tmp_path), "--out-dir", str(out),
             "--allow-other-manifest", "--protocol", "folds", "--folds-csv", str(folds), "--n-shots", "5",
             "--samples", "0"], generator_factory=ScriptedGen, tokenizer=FakeTokenizer())
    import json
    recs = [json.loads(x) for x in (out / "responses.jsonl").read_text().splitlines()]
    assert sorted(r["subject_id"] for r in recs) == ids and ScriptedGen.prefills == 3
    assert all("fold" in r and r["n_shots"] == 5 and r["samples"] == [] for r in recs)
    for r in recs:
        t = {c["fraction"]: c for c in r["truncation"]}
        assert r["greedy"]["pred"] == labels[r["subject_id"]] and t[1.0]["slot_pred"] == labels[r["subject_id"]]
        assert t[0.0]["slot_pred"] == 0  # the empty explanation always reads 'N'
    info = json.loads((out / "run_info.json").read_text())
    assert info["protocol"] == "folds" and len(info["prefix_sha256"]) == 3
    with pytest.raises(SystemExit, match="official: DAIC only"):
        fp.main(["--manifest", str(manifest), "--model-dir", str(tmp_path), "--out-dir", str(tmp_path / "x"),
                 "--allow-other-manifest"], generator_factory=ScriptedGen, tokenizer=FakeTokenizer())
