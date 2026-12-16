import json

from experiments.kimi_v3 import analyze_explain_hurts as aeh
from experiments.kimi_v3 import analyze_phq8_item_accuracy as aph
from experiments.kimi_v3 import analyze_reject_band as arb
from experiments.kimi_v3 import analyze_reject_band_baselines as arbb


def test_analyze_phq8_item_accuracy_smoke(tmp_path):
    (tmp_path / "train_split_Depression_AVEC2017.csv").write_text(
        "Participant_ID,PHQ8_Binary,PHQ8_Score,Gender,PHQ8_NoInterest,PHQ8_Depressed,PHQ8_Sleep,PHQ8_Tired,"
        "PHQ8_Appetite,PHQ8_Failure,PHQ8_Concentrating,PHQ8_Moving\n"
        "100,0,2,1,0,1,1,0,0,0,0,0\n101,1,12,0,2,2,2,2,2,1,1,0\n"
    )
    (tmp_path / "dev_split_Depression_AVEC2017.csv").write_text(
        "Participant_ID,PHQ8_Binary,PHQ8_Score,Gender,PHQ8_NoInterest,PHQ8_Depressed,PHQ8_Sleep,PHQ8_Tired,"
        "PHQ8_Appetite,PHQ8_Failure,PHQ8_Concentrating,PHQ8_Moving\n"
        "102,1,14,1,2,2,2,2,2,2,1,1\n"
    )
    k = tmp_path / "kimi.jsonl"
    q = tmp_path / "qwen.jsonl"
    k.write_text(
        '{"subject_id":"100","phq8_items":[0,1,1,0,0,0,0,0],"phq8_total":2}\n'
        '{"subject_id":"101","phq8_items":[2,2,2,2,0,1,1,0],"phq8_total":10}\n'
        '{"subject_id":"102","phq8_items":[2,2,2,2,0,2,1,1],"phq8_total":12}\n'
    )
    q.write_text(k.read_text())
    out = tmp_path / "out.json"
    aph.main(["--daic-dir", str(tmp_path), "--kimi-traindev", str(k), "--qwen-traindev", str(q), "--out-json", str(out)])
    res = json.loads(out.read_text())
    assert res["traindev"]["n"] == 3 and res["traindev"]["total_kimi"]["macro_f1"] == 1.0


def test_analyze_explain_hurts_counts_flips(tmp_path):
    dec = tmp_path / "dec.jsonl"
    exp = tmp_path / "exp.jsonl"
    dec.write_text('{"subject_id":"1","label":1,"pred":1}\n{"subject_id":"2","label":0,"pred":0}\n')
    exp.write_text(
        '{"subject_id":"1","label":1,"pred":0,"explanation":"Symptoms present. However, insufficient evidence."}\n'
        '{"subject_id":"2","label":0,"pred":1,"explanation":"Although happy, reports stress."}\n'
    )
    res = aeh.analyze_pair(dec, exp)
    assert res["hurts_total"] == 2 and res["new_fn"] == 1 and res["new_fp"] == 1
    assert res["cues_hurts"]["contrastive_hedge"] == 100.0


def test_analyze_reject_band_and_cascade():
    gold = {"1": {"score": 2.0, "y": 0}, "2": {"score": 9.0, "y": 0}, "3": {"score": 11.0, "y": 1}, "4": {"score": 18.0, "y": 1}}
    prim = {"1": {"phq8_total": 2}, "2": {"phq8_total": 8}, "3": {"phq8_total": 9}, "4": {"phq8_total": 16}}
    casc = {"1": {"phq8_total": 2}, "2": {"phq8_total": 6}, "3": {"phq8_total": 12}, "4": {"phq8_total": 16}}
    res = arb.analyze_band_and_cascade(gold, prim, casc, lo=7, hi=9)
    assert res["abstained"] == 2 and res["decided"]["macro_f1"] == 1.0 and res["cascade_full"]["macro_f1"] == 1.0


def test_analyze_reject_band_baselines_and_bootstrap():
    phq = {
        "1": {"subject_id": "1", "label": 0, "phq8_total": 1},
        "2": {"subject_id": "2", "label": 0, "phq8_total": 3},
        "3": {"subject_id": "3", "label": 1, "phq8_total": 8},
        "4": {"subject_id": "4", "label": 1, "phq8_total": 9},
        "5": {"subject_id": "5", "label": 1, "phq8_total": 11},
        "6": {"subject_id": "6", "label": 1, "phq8_total": 16},
    }
    v3 = {
        "1": {"subject_id": "1", "label": 0, "pred": 0, "label_logprob": {"Depressed": -5.0, "Non-depressed": -0.01}},
        "2": {"subject_id": "2", "label": 0, "pred": 0, "label_logprob": {"Depressed": -4.0, "Non-depressed": -0.02}},
        "3": {"subject_id": "3", "label": 1, "pred": 0, "label_logprob": {"Depressed": -1.0, "Non-depressed": -0.5}},
        "4": {"subject_id": "4", "label": 1, "pred": 0, "label_logprob": {"Depressed": -0.8, "Non-depressed": -0.6}},
        "5": {"subject_id": "5", "label": 1, "pred": 1, "label_logprob": {"Depressed": -0.02, "Non-depressed": -4.5}},
        "6": {"subject_id": "6", "label": 1, "pred": 1, "label_logprob": {"Depressed": -0.01, "Non-depressed": -6.0}},
    }
    r1 = arbb.analyze_run("toy", phq, v3, band=(7, 9), train_best_t=8)
    r2 = arbb.analyze_run("toy", phq, v3, band=(7, 9), train_best_t=8)
    assert r1 == r2
    assert r1["band_decided"]["macro_f1"] == 1.0
    assert r1["abstained"] == 2 and r1["decided"] == 4
    ci = r1["band_vs_symmetric_at_matched_cov"]["delta_macro_f1_ci95"]
    assert len(ci) == 2 and ci[0] <= ci[1]
    assert "band_minus_v3_pred" in r1["v3_logprob_baselines"]["abs_sum_logodds"]
