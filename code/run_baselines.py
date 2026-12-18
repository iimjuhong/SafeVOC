"""Train, lock and verify M01–M03 without initializing any LLM client."""
import argparse
import json
from pathlib import Path
from time import perf_counter

from safevoc.artifacts import RESULTS_FILE
from safevoc.baseline import prepare_classical
from safevoc.bert import prepare_bert
from safevoc.data import EVALUATION_COHORTS, prepare
from safevoc.execution import runtime_details
from safevoc.io import read_json, write_json
from safevoc.partial_baselines import (BASELINE_RUNTIME, evaluate_baselines, record_commitment, seal_baselines)
from validate_artifacts import verify_artifacts
from safevoc.freeze import write_once


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"])
    parser.add_argument("--revision", help="Exact Hugging Face BERT checkpoint revision.")
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    prepared = prepare(args.root)
    commitment = record_commitment(prepared, run_dir)
    print(json.dumps({"decisions_sha256": commitment["decisions_sha256"]}), flush=True)
    if not (run_dir / RESULTS_FILE).is_file():
        started = perf_counter()
        classical = prepare_classical(prepared, run_dir)
        bert = prepare_bert(prepared, run_dir, device=args.device, revision=args.revision,
                            progress=lambda event: print(json.dumps(event), flush=True), max_seed_seconds=3600)
        if not (run_dir / BASELINE_RUNTIME).is_file():
            write_once(run_dir / BASELINE_RUNTIME, {**runtime_details(),
                       "training_and_loading_wall_clock_seconds": perf_counter() - started,
                       "classical_timing": classical.one_off, "bert_device": bert.metadata["device_name"]})
        lock = seal_baselines(prepared, classical, bert, run_dir)
        print(json.dumps({"validation_macro_f1": lock["scores"], "baseline_representative": lock["selected"]["baseline"],
                          "partial_lock_sha256": lock["hash"]}), flush=True)
        evaluate_baselines(prepared, bert, run_dir)

    result = read_json(run_dir / RESULTS_FILE)
    for cohort in EVALUATION_COHORTS:
        print(json.dumps({"cohort": cohort, "macro_f1": {
            method: {"value": row["macro_f1"], "ci95": row["macro_f1_ci95"]}
            for method, row in result[cohort]["methods"].items() if row is not None},
            "evaluation_summaries_printed": 0}), flush=True)
    report = verify_artifacts(prepared, run_dir)
    write_json(run_dir / "verification.json", report)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
