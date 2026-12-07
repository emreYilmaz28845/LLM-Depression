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
