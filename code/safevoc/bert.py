"""BERT trained with one loss contribution per complaint document."""
import os
import random
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .io import file_hash, write_json
from .metrics import best, macro_f1


@dataclass(repr=False)
class BertRuns:
    tokenizer: object
    checkpoints: dict
    validation: dict
    metadata: dict
    device: torch.device

    def load_seed(self, seed):
        from transformers import AutoConfig, AutoModelForSequenceClassification

        selected = self.checkpoints[seed]
        path = Path(selected["path"])
        if file_hash(path) != selected["sha256"]:
            raise ValueError(f"BERT 체크포인트 해시 불일치 (seed {seed})")
        config = AutoConfig.from_pretrained(path.parent)
        model = AutoModelForSequenceClassification.from_config(config)
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        return model.to(self.device).eval()


def window_inputs(tokenizer, text, config):
    windows = tokenizer(text, truncation=True, max_length=config["max_seq_length"],
                        stride=config["overlap_tokens"], return_overflowing_tokens=True)
    return [{key: windows[key][index] for key in tokenizer.model_input_names if key in windows}
            for index in range(len(windows["input_ids"]))]


def pooled_logits(model, tokenizer, documents, device):
    windows = [window for document in documents for window in document]
    inputs = tokenizer.pad(windows, padding=True, return_tensors="pt").to(device)
    logits = model(**inputs).logits
    groups = logits.split([len(document) for document in documents])
    return torch.stack([group.mean(dim=0) for group in groups])


def _save_weights(model, path):
    temporary = path.with_suffix(".tmp")
    torch.save(model.state_dict(), temporary)
    os.replace(temporary, path)



class BertTimeLimit(RuntimeError):
    pass


def choose_device(requested=None):
    if requested:
        device = torch.device(requested)
        if ((device.type == "cuda" and not torch.cuda.is_available())
                or (device.type == "mps" and not torch.backends.mps.is_available())):
            raise RuntimeError(f"BERT 장치를 사용할 수 없습니다 ({device.type}).")
        return device
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def _device_name(device):
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    return "Apple GPU (MPS)" if device.type == "mps" else "CPU"


def fit_bert(prepared, run_dir, batch_size=2, *, device=None, revision=None, progress=None, max_seed_seconds=None):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    settings = prepared.config["supervised_initial_values"]["bert"]
    device = choose_device(device)
    window_config = {"max_seq_length": settings["max_seq_length"],
                     "overlap_tokens": int(settings["long_document_policy"].split("stride")[1].split()[0]
                                           .rstrip(","))}
    tokenizer = AutoTokenizer.from_pretrained(settings["model_id"], use_fast=True, revision=revision)
    if not tokenizer.is_fast:
        raise RuntimeError("BERT에는 overflow/stride를 지원하는 fast tokenizer가 필요합니다.")
    started = perf_counter()
    training = [window_inputs(tokenizer, example.query.summary, window_config) for example in prepared.train]
    valid = [window_inputs(tokenizer, query.summary, window_config) for query in prepared.validation]
    train_labels = [example.grade - 1 for example in prepared.train]
    val_gold = [prepared.validation_gold[query.odi] for query in prepared.validation]
    tokenization_seconds = perf_counter() - started
    paths, predictions, details = {}, {}, {}
    torch.use_deterministic_algorithms(True, warn_only=True)
    for seed in settings["seeds"]:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        generator = torch.Generator().manual_seed(seed)
        path = Path(run_dir) / "bert" / str(seed) / "model.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        started = perf_counter()
        if progress:
            progress({"event": "seed_started", "seed": seed, "device": _device_name(device)})
        model = AutoModelForSequenceClassification.from_pretrained(
            settings["model_id"], num_labels=4, revision=revision).to(device)
        model.config.save_pretrained(path.parent)
        optimizer = torch.optim.AdamW(model.parameters(), lr=settings["learning_rate"])
        scores = {}
        for epoch in range(1, settings["max_epochs"] + 1):
            epoch_started = perf_counter()
            model.train()
            order = torch.randperm(len(training), generator=generator).tolist()
            for start in range(0, len(order), batch_size):
                batch = order[start:start + batch_size]
                logits = pooled_logits(model, tokenizer, [training[index] for index in batch], device)
                labels = torch.tensor([train_labels[index] for index in batch], device=device)
                optimizer.zero_grad(set_to_none=True)
                F.cross_entropy(logits, labels).backward()
                optimizer.step()
                if max_seed_seconds is not None and perf_counter() - started > max_seed_seconds:
                    raise BertTimeLimit(f"BERT seed {seed}가 허용 시간 {max_seed_seconds:g}초를 초과했습니다.")
            model.eval()
            with torch.inference_mode():
                prediction = [int(pooled_logits(model, tokenizer, [doc], device).argmax().item()) + 1
                              for doc in valid]
            scores[epoch] = macro_f1(val_gold, prediction)
            if best(scores) == epoch:
                _save_weights(model, path)
                predictions[seed] = prediction
            _sync(device)
            elapsed = perf_counter() - started
            epoch_seconds = perf_counter() - epoch_started
            projected_seconds = elapsed + (settings["max_epochs"] - epoch) * epoch_seconds
            if progress:
                progress({"event": "epoch_done", "seed": seed, "epoch": epoch, "validation_macro_f1": scores[epoch],
                          "elapsed_seconds": elapsed, "projected_seed_seconds": projected_seconds})
            if max_seed_seconds is not None and epoch < settings["max_epochs"] and projected_seconds > max_seed_seconds:
                raise BertTimeLimit(f"BERT seed {seed} 예상 {projected_seconds:.0f}초. 허용 시간 {max_seed_seconds:g}초를 초과합니다.")
        paths[seed] = {"path": path, "sha256": file_hash(path),
                       "config_sha256": file_hash(path.parent / "config.json")}
        details[str(seed)] = {"epoch": best(scores), "validation_macro_f1": scores[best(scores)],
                              "epoch_scores": {str(epoch): score for epoch, score in scores.items()},
                              "training_and_validation_seconds": perf_counter() - started,
                              "optimizer": optimizer.defaults,
                              "pretrained_commit": getattr(model.config, "_commit_hash", None) or revision,
                              "config": model.config.to_dict()}
        del model, optimizer
    tokenizer.save_pretrained(Path(run_dir) / "bert" / "tokenizer")
    metadata = {"model_id": settings["model_id"], "device": str(device),
                "device_name": _device_name(device), "cpu_threads": torch.get_num_threads(),
                "precision": "float32", "batch_size_documents": batch_size, "window": window_config,
                "tokenization_seconds": tokenization_seconds, "primary_seed": settings["primary_seed"],
                "seeds": details}
    write_json(Path(run_dir) / "bert" / "training.json", metadata)
    return BertRuns(tokenizer, paths, predictions, metadata, device)


def prepare_bert(prepared, run_dir, *, device=None, revision=None, progress=None, max_seed_seconds=None,
                 load_only=False):
    from transformers import AutoTokenizer

    from .baseline_inputs import baseline_inputs, matching_baseline_inputs
    from .data import require
    from .io import read_json, value_hash

    run_dir = Path(run_dir)
    manifest = run_dir / "bert" / "checkpoints.json"
    if not manifest.is_file():
        require(not load_only, "BERT 체크포인트 매니페스트가 없습니다.")
        trained = fit_bert(prepared, run_dir, device=device, revision=revision,
                           progress=progress, max_seed_seconds=max_seed_seconds)
        entries = {str(seed): {**record, "path": record["path"].relative_to(run_dir).as_posix()}
                   for seed, record in trained.checkpoints.items()}
        write_json(manifest, {"training_inputs_sha256": value_hash(baseline_inputs(prepared)), "checkpoints": entries,
                              "validation": {str(seed): values for seed, values in trained.validation.items()},
                              "training_metadata_sha256": file_hash(run_dir / "bert" / "training.json"),
                              "tokenizer_sha256": {path.name: file_hash(path)
                                                   for path in (run_dir / "bert" / "tokenizer").iterdir()
                                                   if path.is_file()}})
        return trained
    saved = read_json(manifest)
    training_path = run_dir / "bert" / "training.json"
    require(matching_baseline_inputs(prepared, saved, saved.get("inputs_sha256") == value_hash(prepared.hashes))
            and saved["training_metadata_sha256"] == file_hash(training_path),
            "BERT 학습 원천이나 기록 해시가 변경됐습니다.")
    tokenizer_dir = run_dir / "bert" / "tokenizer"
    require(saved["tokenizer_sha256"] == {path.name: file_hash(path) for path in tokenizer_dir.iterdir()
                                         if path.is_file()}, "BERT 토크나이저 파일 해시가 변경됐습니다.")
    paths = {int(seed): {**record, "path": run_dir / record["path"]}
             for seed, record in saved["checkpoints"].items()}
    for data in paths.values():
        path = data["path"]
        require(file_hash(path) == data["sha256"] and file_hash(path.parent / "config.json") == data["config_sha256"],
                "BERT 경로 또는 체크포인트 파일 해시 불일치")
    device = choose_device(device)
    return BertRuns(AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True), paths,
                    {int(seed): values for seed, values in saved["validation"].items()}, read_json(training_path), device)
