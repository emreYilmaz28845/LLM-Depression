"""The clean-validation Turkish LoRA config: one changed key, disjoint subject roles."""

from pathlib import Path

import yaml

from src.data.split_utils import assign_stratified_group_folds
from src.train import _resolve_training_subject_splits

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs/experiments/text_accum4"
BASE = "turkish_pooled_t17_text_only_harmonized_selmacrof1_likelihood_v1_promptcontext_v1_qwen38_27b_accum4w10"


def _load(name: str) -> dict:
    return yaml.safe_load((CONFIG_DIR / f"{name}.yaml").read_text(encoding="utf-8"))


def test_only_the_cv_protocol_changes() -> None:
    old, new = _load(BASE), _load(f"{BASE}_cleanval")
    assert old["split"].pop("cv_protocol") == "train_val"
    assert new["split"].pop("cv_protocol") == "train_val_test"
    assert old == new


def test_selection_and_reported_subjects_are_disjoint(tmp_path) -> None:
    import json

    labels = {f"s{i:03d}": int(i < 83) for i in range(120)}
    folds = assign_stratified_group_folds(labels, 5, 1337)
    folds_path = tmp_path / "folds.json"
    folds_path.write_text(json.dumps(folds), encoding="utf-8")
    metadata = {"folds_path": str(folds_path)}
    config = _load(f"{BASE}_cleanval")
    for fold in range(5):
        plan = _resolve_training_subject_splits(config, metadata, labels, fold)
        train, val, test = (
            set(plan[key]) for key in ("train_subject_ids", "selection_subject_ids", "final_eval_subject_ids")
        )
        assert test == set(folds[fold]["final_eval_subject_ids"])
        assert not (train & val or train & test or val & test)
        assert train | val | test == set(labels)
        assert plan["selection_mode"] == "inner_split"
        assert {labels[s] for s in val} == {0, 1}
