"""Unit tests for Todo #22: DAIC train+dev 5-fold CV, Turkish nested 10-pair 3-fold CV,
Kimi manyshot_phq8 build/parse, and nested reject-band analysis."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import pytest

from experiments.kimi_v3 import analyze_reject_band_manyshot as ms_band
from experiments.kimi_v3 import kimi_v3_zeroshot as kv3
from experiments.manyshot_qwen_explain import run_qwen_manyshot_explain as ms

WORKTREE_ROOT = Path(__file__).resolve().parents[1]
DAIC_TD_FOLDS = WORKTREE_ROOT / "experiments/manyshot_qwen_explain/daic_traindev142_cv5_seed100_folds.csv"


def test_daic_traindev142_folds_csv_integrity() -> None:
    assert DAIC_TD_FOLDS.exists()
    assert ms.sha256_file(DAIC_TD_FOLDS) == ms.DAIC_TRAINDEV142_FOLDS_SHA256
    test_by_fold: dict[int, set[str]] = defaultdict(set)
    train_by_fold: dict[int, set[str]] = defaultdict(set)
    labels: dict[str, int] = {}
    with DAIC_TD_FOLDS.open(newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            assert r["dataset"] == "daic"
            sid, fold, lbl = r["subject_id"], int(r["fold"]), int(r["label"])
            if sid in labels:
                assert labels[sid] == lbl
            labels[sid] = lbl
            if r["role"] == "test":
                test_by_fold[fold].add(sid)
            elif r["role"] == "train":
                train_by_fold[fold].add(sid)
            else:
                pytest.fail(f"Unexpected role: {r['role']}")

    assert len(labels) == 142
    assert sum(labels.values()) == 42
    all_sids = set(labels)
    union_test = set()
    for k in range(5):
        assert not (test_by_fold[k] & train_by_fold[k])
        assert test_by_fold[k] | train_by_fold[k] == all_sids
        assert not (union_test & test_by_fold[k])
        union_test |= test_by_fold[k]
    assert union_test == all_sids


def _synthetic_turkish(n_per_fold: int = 4) -> tuple[dict[str, dict], dict[str, dict]]:
    subjects: dict[str, dict] = {}
    fold_of: dict[str, int] = {}
    idx = 0
    for k in range(5):
        for j in range(n_per_fold):
            sid = f"T{idx:03d}"
            lbl = int(j % 2 == 0)
            subjects[sid] = {
                "subject_id": sid,
                "split": "all",
                "label": lbl,
                "score": 20.0 if lbl else 8.0,
                "text": f"[Positive question set]\nText for {sid}.",
            }
            fold_of[sid] = k
            idx += 1
    folds = {
        sid: {"fold": k, "train": {s for s, fk in fold_of.items() if fk != k}}
        for sid, k in fold_of.items()
    }
    return subjects, folds


def test_build_nested_pair_tasks_zero_leakage_and_symmetry() -> None:
    subjects, folds = _synthetic_turkish(n_per_fold=4)
    tasks = ms.build_nested_pair_tasks(subjects, folds, shot_seed=0)
    # 20 subjects * 4 outer folds each = 80 tasks across 10 unordered pairs
    assert len(tasks) == 80
    pairs_seen = [t["pair"] for t in tasks]
    unique_pairs = []
    for p in pairs_seen:
        if not unique_pairs or unique_pairs[-1] != p:
            unique_pairs.append(p)
    # Pairs must be contiguous (10 unique prefix groups)
    assert len(unique_pairs) == 10
    assert len(set(unique_pairs)) == 10

    seen_keys = set()
    shots_by_pair: dict[str, list[str]] = {}
    for t in tasks:
        sid = t["target"]["subject_id"]
        tkey = t["task_key"]
        assert tkey not in seen_keys
        seen_keys.add(tkey)
        shot_sids = [s["subject_id"] for s in t["shots"]]
        assert sid not in shot_sids
        assert len(shot_sids) == 12  # 3 folds * 4 subjects
        for s_id in shot_sids:
            assert folds[s_id]["fold"] not in (t["inner_fold"], t["outer_fold"])
        pair = t["pair"]
        if pair in shots_by_pair:
            assert shots_by_pair[pair] == shot_sids
        else:
            shots_by_pair[pair] = shot_sids


def test_kimi_build_and_parse_manyshot_phq8_nested_pairs(tmp_path: Path) -> None:
    subjects, folds = _synthetic_turkish(n_per_fold=2)
    # Build synthetic manifest & folds csv
    manifest = tmp_path / "tr_manifest.jsonl"
    manifest_rows = []
    for sid, rec in subjects.items():
        for cond, _title in ms.TURKISH_CONDITIONS:
            manifest_rows.append({
                "dataset": "turkish",
                "dataset_variant": cond,
                "sample_id": f"{sid}_{cond}_1",
                "chunk_id": "1",
                "subject_id": sid,
                "patient_id": sid,
                "label": rec["label"],
                "score": rec["score"],
                "question_type": cond,
                "question_id": f"{cond}_1",
                "text": f"{cond} answer for {sid}",
                "transcript": f"{cond} answer for {sid}",
            })
    manifest.write_text("".join(json.dumps(r) + "\n" for r in manifest_rows))

    folds_csv = tmp_path / "folds.csv"
    with folds_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dataset", "subject_id", "fold", "role", "label"])
        for k in range(5):
            for sid, info in folds.items():
                role = "test" if info["fold"] == k else "train"
                w.writerow(["turkish", sid, k, role, subjects[sid]["label"]])

    prompts_path = tmp_path / "prompts.jsonl"
    kv3.build(
        dataset="turkish",
        manifest=manifest,
        out=prompts_path,
        allow_other_manifest=True,
        prompt="manyshot_phq8",
        protocol="nested-pairs",
        folds_csv=folds_csv,
        n_shots=-1,
        shot_seed=0,
    )
    prompt_rows = [json.loads(l) for l in prompts_path.read_text().splitlines() if l.strip()]
    assert len(prompt_rows) == 40  # 10 subjects * 4 outer folds
    assert len({r["system_sha256"] for r in prompt_rows}) == 10
    assert len({r["key"] for r in prompt_rows}) == 40

    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    for r in prompt_rows:
        items = [2] * 8 if r["label"] == 1 else [0] * 8
        content = json.dumps({"items": items, "explanation": "Synthetic evidence."})
        (raw_dir / f"{r['key']}.json").write_text(json.dumps({
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
        }))

    out_dir = tmp_path / "parsed"
    m = kv3.parse(prompts_path, raw_dir, out_dir)
    assert m["complete"] is True
    assert m["macro_f1"] == 1.0
    parsed = [json.loads(l) for l in (out_dir / "responses.jsonl").read_text().splitlines() if l.strip()]
    assert len(parsed) == 40
    assert all(p["phq8_total"] in (0, 16) for p in parsed)
    assert all("outer_fold" in p and "inner_fold" in p for p in parsed)


def test_analyze_reject_band_manyshot_daic_and_turkish() -> None:
    # Synthetic DAIC train+dev (n=40) and test (n=20)
    tr_map = {}
    for i in range(40):
        y = int(i < 20)
        # Clear scores + FN at 9 (y=1) and FP at 10 (y=0) -> optimal band [9, 10]
        tot = 15 if (y == 1 and i < 16) else (9 if y == 1 else (3 if i < 36 else 10))
        tr_map[str(300 + i)] = {"subject_id": str(300 + i), "label": y, "phq8_total": tot}
    te_map = {}
    for i in range(20):
        y = int(i < 10)
        tot = 15 if (y == 1 and i < 8) else (9 if y == 1 else (3 if i < 18 else 10))
        te_map[str(500 + i)] = {"subject_id": str(500 + i), "label": y, "phq8_total": tot}

    res_daic = ms_band.eval_daic_model("Synthetic DAIC", tr_map, te_map, gold=None, n_boot=200)
    assert res_daic["primary_rule_v2"]["band"] == [9, 10]
    assert res_daic["primary_rule_v2"]["test"]["macro_f1"] == 1.0

    # Synthetic Turkish outer (n=25) + nested (n=100)
    outer_map = {}
    for k in range(5):
        for j in range(5):
            sid = f"S{k}_{j}"
            y = int(j < 3)
            tot = 16 if (y == 1 and j < 2) else (8 if y == 1 else (2 if j == 3 else 9))
            outer_map[sid] = {"subject_id": sid, "fold": k, "label": y, "phq8_total": tot}
    nested_rows = []
    for of in range(5):
        for sid, rec in outer_map.items():
            if rec["fold"] != of:
                nested_rows.append({
                    "subject_id": sid,
                    "outer_fold": of,
                    "inner_fold": rec["fold"],
                    "label": rec["label"],
                    "phq8_total": rec["phq8_total"],
                })
    res_tr = ms_band.eval_turkish_nested_model("Synthetic TR", outer_map, nested_rows, n_boot=200)
    assert res_tr["n"] == 25
    assert res_tr["n_nested_records"] == 100
    assert res_tr["cv_free_by_floor"]["0.80"]["pooled"]["macro_f1"] >= 0.95
