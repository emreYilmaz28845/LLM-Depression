import json

from experiments.papermaxxing import qwen_simulate as qs


def test_build_sources_full_mask_and_dataset_instruction(tmp_path, capsys):
    d = tmp_path / "run"
    d.mkdir()
    rows = [{"subject_id": "a", "pred": 1, "label": 1, "explanation": "Depressive mood, depression; not depressed."},
            {"subject_id": "b", "pred": 0, "label": 1, "explanation": "Depresif değil, depresyonu yok."},
            {"subject_id": "c", "pred": None, "label": 0, "explanation": "unparsed"}]
    (d / "responses.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "in.jsonl"
    qs.build_sources(out, [f"tr=turkish:{d}", f"en=daic:{d}"])
    got = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(got) == 8  # 2 parsed answers x 2 variants x 2 sources
    masked = {(g["run"], g["subject"]): g["text"] for g in got if g["variant"] == "masked_full"}
    assert all("depress" not in t.lower() and "depresyon" not in t.lower() and "depresif" not in t.lower()
               for t in masked.values())
    assert masked[("en", "a")] == "[DECISION] mood, [DECISION]; [DECISION]."
    tr = next(g for g in got if g["run"] == "tr")
    assert "BDI-II >= 17" in tr["system"] and "DAIC-WOZ" not in tr["system"]
    en = next(g for g in got if g["run"] == "en")
    assert "PHQ-8 >= 10" in en["system"]
    res = tmp_path / "res.jsonl"
    res.write_text("".join(json.dumps({"key": g["key"], "run": g["run"], "variant": g["variant"], "pred": g["pred"],
                                       "label": g["label"], "slot_pred": g["pred"]}) + "\n" for g in got))
    qs.report_sources(res, out)
    table = capsys.readouterr().out
    assert "| tr | masked_full | 2 | 0 | 2 (100%)" in table
