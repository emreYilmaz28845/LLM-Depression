import json

from experiments.papermaxxing import evidence_deletion as ed
from tests.test_faithfulness_probe import ScriptedGen

TX = "[Q1]\nI feel very tired lately. I sleep badly.\nok\n\n[Q2]\nthe weather is fine today\nI like my job a lot"


def test_quotes_locate_and_rebuild_keep_headers():
    us = ed.units(TX)
    assert sum(u["header"] for u in us) == 2
    cited, found = ed.locate(ed.quotes('She says "very tired" and \'sleep badly\', also "never said this".'), us)
    assert found == 2 and [us[i]["text"] for i in sorted(cited)] == ["I feel very tired lately.", "I sleep badly."]
    out = ed.rebuild(TX, us, cited)
    assert out == "[Q1]\nok\n\n[Q2]\nthe weather is fine today\nI like my job a lot"
    assert ed.quotes('"[Q1]"') == []  # one word: not a quote


def test_random_control_is_length_matched_seeded_and_never_cited():
    us = ed.units(TX)
    cited, _ = ed.locate(['"very tired"'], us)
    r0, r0b = ed.matched_random(us, cited, 0), ed.matched_random(us, cited, 0)
    assert r0 == r0b and len(r0) == len(cited) and not (r0 & cited)
    assert all(not us[i]["header"] for i in r0)
    conds, stats = ed.conditions({"text": TX}, 'quotes "very tired"', 3)
    assert set(conds) == {"orig", "cited", "rand0", "rand1", "rand2"} and conds["orig"] == TX
    assert "tired" not in conds["cited"] and stats["cited_units"] == 1 and len(stats["random_words"]) == 3
    none, st = ed.conditions({"text": TX}, "no quotes here", 3)
    assert none == {} and st["n_quotes"] == 0 and st["cited_units"] == 0


class TiredGen(ScriptedGen):
    """Answers Depressed with a quote while the target transcript (last 'Transcript:' block) contains 'tired'."""

    def logprobs(self, last):
        text = "".join(map(chr, last[-1]))
        cut = text.rfind("</think>\n\n")
        user, gen = text[:cut], text[cut + len("</think>\n\n"):]
        ans = ('{"explanation": "says \'very tired\'", "label": "Depressed"}' if "tired" in user[user.rfind("Transcript:"):]
               else '{"explanation": "no symptoms", "label": "Non-depressed"}')
        nxt = ans[len(gen)] if ans.startswith(gen) and len(gen) < len(ans) else "|"
        row = self.torch.full((1, 256), -20.0)
        row[0, ord(nxt)] = 0.0
        return self.torch.log_softmax(row, -1)


def test_main_runs_conditions_and_skips_targets_without_quotes(tmp_path):
    from tests.test_run_qwen_manyshot_explain import FakeTokenizer, _write_folds

    manifest, folds, ref = tmp_path / "m.jsonl", tmp_path / "f.csv", tmp_path / "ref"
    ids = [str(300 + i) for i in range(6)]
    labels = {s: int(i % 2 == 0) for i, s in enumerate(ids)}
    with manifest.open("w") as f:
        for s in ids:
            body = "I feel very tired lately.\nok\nnice day today\nmy job is fine" if labels[s] else "ok\nnice day today\nfine"
            f.write(json.dumps({"subject_id": s, "split_original": "train", "label": labels[s],
                                "full_participant_transcript": f"words of {s}\n{body}"}) + "\n")
    _write_folds(folds, "daic", ids, labels)
    ref.mkdir()
    with (ref / "responses.jsonl").open("w") as f:
        for s in ids:
            raw = ('{"explanation": "says \'very tired\'", "label": "Depressed"}' if labels[s] else
                   '{"explanation": "no symptoms", "label": "Non-depressed"}')
            f.write(json.dumps({"subject_id": s, "explanation": raw.split('"')[3], "raw_answer": raw,
                                "pred": labels[s], "example_subjects": []}) + "\n")
    TiredGen.answers = {s: "" for s in ids}
    out = tmp_path / "out"
    args = ["--manifest", str(manifest), "--model-dir", str(tmp_path), "--out-dir", str(out), "--folds-csv", str(folds),
            "--n-shots", "0", "--reference-dir", str(ref), "--random-seeds", "2", "--allow-other-manifest"]
    ed.main(args, generator_factory=TiredGen, tokenizer=FakeTokenizer())
    recs = {r["subject_id"]: r for r in map(json.loads, (out / "responses.jsonl").read_text().splitlines())}
    assert sorted(recs) == ids
    for s in ids:
        r = recs[s]
        if not labels[s]:
            assert r["eligible"] is False
            continue
        c = r["conditions"]
        assert c["orig"]["pred"] == 1 and c["orig"]["reference_identical"]
        assert c["cited"]["pred"] == 0 and c["rand0"]["pred"] == 1 and c["rand1"]["pred"] == 1
        assert c["cited"]["slot"]["slot_pred"] == 0
    ed.main(args, generator_factory=TiredGen, tokenizer=FakeTokenizer())  # resume: nothing new
    assert len((out / "responses.jsonl").read_text().splitlines()) == len(ids)
