"""Hash the effective inputs to baseline training and validation."""
from pathlib import Path

from .io import value_hash


def baseline_inputs(prepared):
    data = prepared.config["data"]
    files = [data["raw_csv"], prepared.release["aligned_train"],
             (Path(data["root"]) / "v1_1_review/SafeVOC_Development_50_v1_1_Compatibility.csv").as_posix()]
    train = [(item.query.odi, item.query.summary, item.grade) for item in prepared.train]
    validation = [(item.odi, item.summary, prepared.validation_gold[item.odi]) for item in prepared.validation]
    supervised = prepared.config["supervised_initial_values"]
    return {"source_sha256": {path: prepared.hashes[path] for path in files},
            "ordered_training_sha256": value_hash(train),
            "ordered_validation_sha256": value_hash(validation),
            "training_settings_sha256": value_hash({"tfidf_lr": supervised["tfidf_lr"],
                "svm_C_candidates": prepared.protocol["svm_C_candidates"], "bert": supervised["bert"]})}


def matching_baseline_inputs(prepared, saved, legacy_matches):
    digest = saved.get("training_inputs_sha256")
    return digest == value_hash(baseline_inputs(prepared)) if digest is not None else legacy_matches
