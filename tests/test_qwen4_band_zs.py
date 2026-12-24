"""Unit tests for Todo #15: Qwen4-35B-A3B 5-fold + zero-shot runner and own-band analysis."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.manyshot_qwen_explain import analyze_qwen4_band_zs as an
from experiments.manyshot_qwen_explain import run_qwen4_vllm_manyshot as runner
from experiments.manyshot_qwen_explain import run_qwen_manyshot_explain as qme


def _fake_subjects() -> dict[str, dict]:
    subjects = {}
    # 10 train+dev subjects (5 pos, 5 neg) + 4 test subjects (2 pos, 2 neg)
    for i in range(10):
        sid = str(300 + i)
        subjects[sid] = {
            "subject_id": sid,
            "split": "train" if i < 8 else "val",
            "label": i % 2,
            "text": f"Transcript for traindev subject {sid}.",
            "score": 14.0 if (i % 2) else 3.0,
        }
    for i in range(4):
        sid = str(400 + i)
        subjects[sid] = {
            "subject_id": sid,
            "split": "test",
            "label": i % 2,
            "text": f"Transcript for test subject {sid}.",
            "score": 15.0 if (i % 2) else 2.0,
        }
    return subjects


def _fake_folds(subjects: dict[str, dict]) -> dict[str, dict]:
    td_sids = sorted(sid for sid, s in subjects.items() if s["split"] in ("train", "val"))
    folds = {}
    for idx, sid in enumerate(td_sids):
        fk = idx % 5
        train_set = {s for j, s in enumerate(td_sids) if j % 5 != fk}
        folds[sid] = {"fold": fk, "train": train_set}
    return folds


def test_build_seed_tasks_traindev_folds_and_zeroshot() -> None:
    subjects = _fake_subjects()
    folds = _fake_folds(subjects)

    # 1. traindev-folds
    args_cv = argparse.Namespace(protocol="traindev-folds", prompt="manyshot_phq8", targets="test")
    tasks_cv, split_cv = runner.build_seed_tasks(args_cv, subjects, seed=0, folds=folds)
    assert split_cv == "traindev_cv5"
    assert len(tasks_cv) == 10
    prefixes_by_fold = {}
    for t in tasks_cv:
        sid = t["target"]["subject_id"]
        fk = t["fold"]
        shot_sids = {s["subject_id"] for s in t["shots"]}
        assert sid not in shot_sids
        assert shot_sids == folds[sid]["train"]
        sys_txt, _ = qme.prompt_texts("daic", t, "manyshot_phq8")
        prefixes_by_fold.setdefault(fk, set()).add(qme.sha256_text(sys_txt))
    assert len(prefixes_by_fold) == 5
    assert all(len(v) == 1 for v in prefixes_by_fold.values())

    # 2. zeroshot_phq8 on test
    args_zs_te = argparse.Namespace(protocol="default", prompt="zeroshot_phq8", targets="test")
    tasks_te, split_te = runner.build_seed_tasks(args_zs_te, subjects, seed=0, folds=None)
    assert split_te == "official_test"
    assert len(tasks_te) == 4
    assert all(len(t["shots"]) == 0 for t in tasks_te)

    # 3. zeroshot_phq8 on traindev
    args_zs_tr = argparse.Namespace(protocol="default", prompt="zeroshot_phq8", targets="traindev")
    tasks_tr, split_tr = runner.build_seed_tasks(args_zs_tr, subjects, seed=0, folds=None)
    assert split_tr == "traindev"
    assert len(tasks_tr) == 10
    assert all(len(t["shots"]) == 0 for t in tasks_tr)


def test_parse_and_metrics_with_fold() -> None:
    subjects = _fake_subjects()
    folds = _fake_folds(subjects)
    args_cv = argparse.Namespace(protocol="traindev-folds", prompt="manyshot_phq8", targets="test")
    tasks, split_name = runner.build_seed_tasks(args_cv, subjects, seed=0, folds=folds)

    records = []
    for t in tasks:
        y = t["target"]["label"]
        items = [2, 2, 2, 2, 1, 1, 1, 1] if y == 1 else [0, 0, 1, 0, 0, 1, 0, 0]
        raw = {
            "choices": [{"message": {"content": json.dumps({"items": items, "explanation": "ok"})},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
            "_seconds": 1.2,
        }
        rec = runner.parse_raw_record(t, raw, "manyshot_phq8", "psha", "usha")
        assert rec["fold"] == t["fold"]
        assert rec["phq8_total"] == sum(items)
        assert rec["pred"] == y
        records.append(rec)

    m = runner.compute_strict_metrics(records, "manyshot_phq8", expected_n=10, split=split_name)
    assert m["complete"] is True
    assert m["macro_f1"] == 1.0
    assert m["auroc_phq8_total"] == 1.0
    assert m["fold_mean"]["n_folds"] == 5
    assert m["fold_mean"]["fold_mean_macro_f1"] == 1.0


def test_analyze_qwen4_band_zs_end_to_end(tmp_path: Path) -> None:
    def write_jsonl(p: Path, rows: list[dict]) -> None:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    # Synthetic traindev (n=40) where totals 8-9 are noisy errors, outside is clean
    tr_rows = []
    for i in range(40):
        y = 1 if i >= 20 else 0
        if i in (17, 18, 19):
            tot = 9  # neg near cutoff -> right at t=10
        elif i in (20, 21, 22):
            tot = 8  # pos near cutoff -> wrong at t=10
        else:
            tot = 15 if y == 1 else 3
        tr_rows.append({"subject_id": str(100 + i), "label": y, "phq8_total": tot, "pred": int(tot >= 10)})

    te_rows_ms = []
    te_rows_zs = []
    for i in range(20):
        y = 1 if i >= 10 else 0
        tot_ms = 8 if i in (10, 11) else (15 if y == 1 else 3)
        tot_zs = 7 if i in (10, 11, 12) else (14 if y == 1 else 4)
        te_rows_ms.append({"subject_id": str(500 + i), "label": y, "phq8_total": tot_ms, "pred": int(tot_ms >= 10)})
        te_rows_zs.append({"subject_id": str(500 + i), "label": y, "phq8_total": tot_zs, "pred": int(tot_zs >= 10)})

    write_jsonl(tmp_path / "ms_tr" / "responses.jsonl", tr_rows)
    write_jsonl(tmp_path / "zs_tr" / "responses.jsonl", tr_rows)
    write_jsonl(tmp_path / "zs_te" / "responses.jsonl", te_rows_zs)
    for s in (0, 1):
        write_jsonl(tmp_path / "ms_seeds" / f"seed_{s}" / "responses.jsonl", te_rows_ms)

    out_dir = tmp_path / "out"
    rc = an.main([
        "--ms-traindev", str(tmp_path / "ms_tr"),
        "--ms-test-seeds-dir", str(tmp_path / "ms_seeds"),
        "--ms-seeds", "0-1",
        "--zs-traindev", str(tmp_path / "zs_tr"),
        "--zs-test", str(tmp_path / "zs_te"),
        "--gold-csv", str(tmp_path / "nonexistent.csv"),
        "--n-boot", "100",
        "--out-dir", str(out_dir),
    ])
    assert rc == 0
    summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["manyshot_own_band"]["primary_rule_v2"]["band"] == [8, 8]
    assert summary["manyshot_own_band"]["primary_rule_v2"]["test"]["macro_f1"] == 1.0
    assert (out_dir / "report.md").exists()
