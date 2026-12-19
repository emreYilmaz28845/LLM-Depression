"""Unit tests for Todo #34 shot-order permutation citation stability & blind consensus-citation judge."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from experiments.manyshot_explainability import judge_consensus_citations as jcc
from experiments.manyshot_explainability import shot_order_stability as sos


def _write_synthetic_daic_runs(tmp_path: Path) -> tuple[list[Path], Path, Path]:
    """Create 3 synthetic DAIC shot-order runs + manifest + embedding cache."""
    shots = [f"s{i}" for i in range(10)]
    targets = [f"t{i}" for i in range(6)]
    labels = {**{f"s{i}": int(i < 5) for i in range(10)}, **{f"t{i}": int(i < 3) for i in range(6)}}

    # Make s0/s1 semantically close to t0/t1, and s8/s9 close to t4/t5
    tx = {}
    for i in range(10):
        base = "sleep fatigue sad hopeless tired" if i < 5 else "happy work travel energy good"
        extra = f" unique{i} anchorA anchorA" if i in (0, 1) else f" unique{i} anchorB anchorB"
        tx[f"s{i}"] = base + extra
    for i in range(6):
        base = "sleep fatigue sad hopeless tired" if i < 3 else "happy work travel energy good"
        extra = " anchorA anchorA" if i < 3 else " anchorB anchorB"
        tx[f"t{i}"] = base + extra

    manifest = tmp_path / "daic_manifest.jsonl"
    manifest.write_text(
        "\n".join(
            json.dumps({"subject_id": sid, "label": labels[sid], "full_participant_transcript": tx[sid]})
            for sid in shots + targets
        )
        + "\n"
    )

    # Synthetic L2 embeddings matching semantic clusters
    emb_dir = tmp_path / "emb_cache"
    emb_dir.mkdir()
    vecs_train, rows_train = [], []
    for i, sid in enumerate(shots):
        v = np.array([1.0, 0.1, 0.01 * i] if i < 5 else [0.1, 1.0, 0.01 * i], dtype=np.float32)
        vecs_train.append(v)
        rows_train.append({"subject_id": sid})
    np.savez(emb_dir / "outer_train.npz", vectors=np.stack(vecs_train))
    (emb_dir / "outer_train_rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows_train) + "\n")

    vecs_eval, rows_eval = [], []
    for i, sid in enumerate(targets):
        v = np.array([1.0, 0.05, 0.0] if i < 3 else [0.05, 1.0, 0.0], dtype=np.float32)
        vecs_eval.append(v)
        rows_eval.append({"subject_id": sid})
    np.savez(emb_dir / "final_eval.npz", vectors=np.stack(vecs_eval))
    (emb_dir / "final_eval_rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows_eval) + "\n")

    orders = [
        shots,
        list(reversed(shots)),
        shots[5:] + shots[:5],
    ]
    run_dirs = []
    for seed, order in enumerate(orders):
        d = tmp_path / f"seed_{seed}"
        d.mkdir()
        (d / "run_info.json").write_text(json.dumps({"shot_seed": seed, "example_subjects": order}))
        rows = []
        for idx, tid in enumerate(targets):
            # t0..t2 consistently cite s0 (consensus 3/3) + first element of current order (position bias)
            # t3..t5 cite s8 in seeds 0 & 1 (consensus 2/3) + first element of current order
            cites = [order[0]]
            if idx < 3:
                cites.append("s0")
            elif seed in (0, 1):
                cites.append("s8")
            # Make t2 flip in seed 2; t5 is INVALID in seed 2
            pred = labels[tid]
            if tid == "t2" and seed == 2:
                pred = 1 - pred
            if tid == "t5" and seed == 2:
                pred = None
            rows.append(
                {
                    "subject_id": tid,
                    "label": labels[tid],
                    "pred": pred,
                    "label_margin": 1.0 if labels[tid] == 1 else -1.0,
                    "cited_examples": [{"number": order.index(c) + 1, "subject_id": c} for c in dict.fromkeys(cites)],
                }
            )
        (d / "responses.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
        run_dirs.append(d)
    return run_dirs, manifest, emb_dir


def test_daic_k_runs_baseline_stability_and_cosine(tmp_path: Path) -> None:
    run_dirs, manifest, emb_dir = _write_synthetic_daic_runs(tmp_path)
    runs = sos.load_k_runs(run_dirs, "daic")
    assert [r["shot_seed"] for r in runs] == [0, 1, 2]

    base = sos.compute_k5_baseline_metrics(runs, "daic", n_boot=200, boot_seed=0)
    assert base["k_orders"] == 3
    assert base["per_seed"][0]["pooled"]["macro_f1"] == 1.0
    assert base["per_seed"][2]["invalid"] == 1
    assert base["per_seed"][2]["pooled"]["macro_f1"] < 1.0  # INVALID counted as wrong + t2 flipped
    assert base["majority_vote"]["pooled"]["macro_f1"] == 1.0
    assert base["decision_stability"]["n_flipped"] == 2  # t2 flipped, t5 invalid->wrong

    stab, per_target = sos.compute_citation_stability(runs, thresholds=(2, 3))
    assert stab["consensus"]["ge3"]["targets_with_consensus"] == 3  # t0..t2 cite s0 in 3/3 orders
    assert stab["consensus"]["ge2"]["targets_with_consensus"] == 6  # t0..t2 + t3..t5
    assert "s0" in per_target["t0"]["consensus"]["ge3"]
    assert "s8" in per_target["t3"]["consensus"]["ge2"]

    tx, lab, emb = sos.load_transcripts_and_embeddings("daic", manifest, emb_dir)
    cos = sos.evaluate_consensus_cosine(runs, per_target, tx, lab, emb, "daic", thresholds=(2, 3))
    assert cos["tfidf_stop_words"] == "english"
    assert cos["representations"]["qwen_emb"]["groups"]["consensus_ge3"]["n"] == 3
    # Consensus examples (s0 for t0..t2) are in the same cluster -> low rank percentile (< 0.5)
    assert cos["representations"]["qwen_emb"]["groups"]["consensus_ge3"]["median_rank"] < 0.5
    assert "spearman_count_vs_rank_percentile" in cos["representations"]["tfidf"]["count_correlation"]


def test_turkish_fold_schema_and_validation(tmp_path: Path) -> None:
    # Per-record example_subjects + fold (Turkish --protocol folds schema)
    shots_f0 = ["p2", "p3", "p4", "p5"]
    shots_f1 = ["p0", "p1", "p4", "p5"]
    runs_dirs = []
    for seed, rev in enumerate((False, True)):
        d = tmp_path / f"tr_seed_{seed}"
        d.mkdir()
        (d / "run_info.json").write_text(json.dumps({"shot_seed": seed}))
        o0 = list(reversed(shots_f0)) if rev else list(shots_f0)
        o1 = list(reversed(shots_f1)) if rev else list(shots_f1)
        recs = [
            {"subject_id": "p0", "label": 1, "pred": 1, "fold": 0, "example_subjects": o0,
             "cited_examples": [{"number": 1, "subject_id": "p2"}]},
            {"subject_id": "p1", "label": 0, "pred": 0, "fold": 0, "example_subjects": o0,
             "cited_examples": [{"number": 1, "subject_id": o0[0]}]},
            {"subject_id": "p2", "label": 1, "pred": 1, "fold": 1, "example_subjects": o1,
             "cited_examples": [{"number": 1, "subject_id": "p0"}]},
            {"subject_id": "p3", "label": 0, "pred": 0, "fold": 1, "example_subjects": o1,
             "cited_examples": [{"number": 1, "subject_id": o1[0]}]},
        ]
        (d / "responses.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
        runs_dirs.append(d)

    runs = sos.load_k_runs(runs_dirs, "turkish")
    base = sos.compute_k5_baseline_metrics(runs, "turkish", n_boot=100, boot_seed=0)
    assert base["primary_aggregation"] == "fold_mean"
    assert base["per_seed"][0]["fold_mean"]["macro_f1"] == 1.0

    # Corrupt shot set in seed 1 -> must fail validation
    bad_d = tmp_path / "tr_bad"
    bad_d.mkdir()
    (bad_d / "run_info.json").write_text(json.dumps({"shot_seed": 2}))
    bad_recs = [
        {"subject_id": "p0", "label": 1, "pred": 1, "fold": 0, "example_subjects": ["p2", "p3", "p4", "p999"],
         "cited_examples": []},
        {"subject_id": "p1", "label": 0, "pred": 0, "fold": 0, "example_subjects": shots_f0, "cited_examples": []},
        {"subject_id": "p2", "label": 1, "pred": 1, "fold": 1, "example_subjects": shots_f1, "cited_examples": []},
        {"subject_id": "p3", "label": 0, "pred": 0, "fold": 1, "example_subjects": shots_f1, "cited_examples": []},
    ]
    (bad_d / "responses.jsonl").write_text("\n".join(json.dumps(r) for r in bad_recs) + "\n")
    with pytest.raises(ValueError, match="Shot set mismatch"):
        sos.load_k_runs([runs_dirs[0], bad_d], "turkish")


def test_paired_bootstrap_diff_helper() -> None:
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    p_good = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    p_bad = np.array([0, 0, 1, 1, 1, 1, 0, 0])
    diff = sos.paired_bootstrap_diff(y, p_bad, p_good, n_boot=500, seed=0)
    assert diff["macro_f1"]["point_diff"] < 0
    assert diff["macro_f1"]["strictly_below_zero"] is True


def test_judge_consensus_citations_ab_symmetry_and_guards(tmp_path: Path) -> None:
    run_dirs, manifest, _ = _write_synthetic_daic_runs(tmp_path)
    runs = sos.load_k_runs(run_dirs, "daic")
    _, per_target = sos.compute_citation_stability(runs, thresholds=(2, 3))
    consensus_data = {"dataset": "daic", "targets": per_target}

    # Guard: refuse non-DAIC
    with pytest.raises(ValueError, match="DAIC-only"):
        jcc.select_eligible_targets({"dataset": "turkish", "targets": {}})

    # Guard: CLI refuses without --i-confirm-daic-transfer-approved
    cpath = tmp_path / "consensus.json"
    cpath.write_text(json.dumps(consensus_data))
    with pytest.raises(SystemExit, match="i-confirm-daic-transfer-approved"):
        jcc.main(["--consensus-json", str(cpath), "--manifest", str(manifest), "--out-dir", str(tmp_path / "jout")])

    # Mock judge that always prefers whichever set has fewer cases (here consensus has 1 case, seed0 has 2 for t1..t5)
    # Specifically, return preferred="A" when "Set A (1 cited" is in prompt, else "B"
    def fake_judge(prompt: str) -> str:
        assert "true label hidden" in prompt
        a_is_better = "Set A (1 cited" in prompt
        return json.dumps({
            "A": {"citation_validity": 5 if a_is_better else 3, "clinical_relevance": 4, "specificity": 4},
            "B": {"citation_validity": 3 if a_is_better else 5, "clinical_relevance": 3, "specificity": 3},
            "preferred": "A" if a_is_better else "B",
            "reason": "Mock judgement.",
        })

    out_dir = tmp_path / "judge_out"
    summary = jcc.run_judge(
        consensus_data=consensus_data,
        manifest=manifest,
        out_dir=out_dir,
        threshold_key="ge2",
        judge_fn=fake_judge,
    )
    assert summary["eligibility"]["eligible"] > 0
    assert summary["n_subjects_complete"] == summary["eligibility"]["eligible"]
    assert summary["wins"]["consensus"] == summary["n_subjects_complete"]
    assert summary["wins"]["seed0"] == 0
    assert summary["mean_scores"]["consensus"]["citation_validity"] == 5.0
    assert summary["mean_scores"]["seed0"]["citation_validity"] == 3.0
    assert (out_dir / "JUDGE_CONSENSUS.md").exists()


def test_vs_zeroshot_and_phq8_band_stability(tmp_path: Path) -> None:
    shots = ["e1", "e2", "e3", "e4"]
    zs_dir = tmp_path / "zs"
    zs_dir.mkdir()
    zs_recs = [
        {"subject_id": "t1", "label": 1, "pred": 1},
        {"subject_id": "t2", "label": 1, "pred": 0},
        {"subject_id": "t3", "label": 0, "pred": 0},
        {"subject_id": "t4", "label": 0, "pred": 1},
    ]
    (zs_dir / "responses.jsonl").write_text("\n".join(json.dumps(r) for r in zs_recs) + "\n")

    run_dirs = []
    # Seed 0: t1=14(1), t2=9(0, in band [8,9]), t3=2(0), t4=8(0, in band [8,9]) -> decided {t1,t3} 100% acc
    # Seed 1: t1=12(1), t2=10(1), t3=3(0), t4=9(0, in band [8,9]) -> decided {t1,t2,t3} 100% acc
    seed_specs = [
        (0, [(1, 1, [2, 2, 2, 2, 2, 2, 1, 1]), (1, 0, [1, 1, 1, 1, 1, 1, 1, 2]),
             (0, 0, [0, 0, 0, 0, 0, 0, 1, 1]), (0, 0, [1, 1, 1, 1, 1, 1, 1, 1])]),
        (1, [(1, 1, [2, 2, 2, 1, 1, 1, 1, 2]), (1, 1, [2, 2, 1, 1, 1, 1, 1, 1]),
             (0, 0, [1, 0, 0, 0, 0, 0, 1, 1]), (0, 0, [1, 1, 1, 1, 1, 1, 1, 2])]),
    ]
    for seed, rows in seed_specs:
        d = tmp_path / f"seed_{seed}"
        d.mkdir()
        (d / "run_info.json").write_text(json.dumps({"shot_seed": seed, "example_subjects": shots}))
        recs = [
            {
                "subject_id": f"t{i+1}",
                "label": lab,
                "pred": pred,
                "phq8_items": items,
                "cited_examples": [],
            }
            for i, (lab, pred, items) in enumerate(rows)
        ]
        (d / "responses.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
        run_dirs.append(d)

    runs = sos.load_k_runs(run_dirs, "daic")
    zs = sos.load_zeroshot_run(zs_dir)
    vs_zs = sos.compute_vs_zeroshot(runs, zs, n_boot=200, boot_seed=0)
    assert len(vs_zs["per_seed"]) == 2
    assert vs_zs["per_seed"][1]["pooled_vs_zeroshot"]["macro_f1"]["point_diff"] > 0

    band = sos.compute_phq8_band_stability(runs, 8, 9, n_boot=200, boot_seed=0)
    assert band["band"] == [8, 9]
    assert band["per_seed"][0]["n_decided"] == 2
    assert band["per_seed"][0]["decided"]["macro_f1"] == 1.0
    assert band["per_seed"][1]["n_decided"] == 3
    assert band["per_seed"][1]["decided"]["macro_f1"] == 1.0
    assert band["band_stability"]["n_abstained_all_seeds"] == 1

