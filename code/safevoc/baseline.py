"""Two supervised baselines sharing training-only TF-IDF features."""
from dataclasses import dataclass
from time import perf_counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from .io import effective_parameters
from .metrics import best, macro_f1


@dataclass(repr=False)
class Classical:
    vectorizer: TfidfVectorizer
    models: dict
    validation: dict
    selection: dict
    one_off: dict

    def predict_one(self, method_id, query):
        features = self.vectorizer.transform([query.summary])
        return int(self.models[method_id].predict(features)[0])


def fit_classical(prepared):
    config = prepared.config["supervised_initial_values"]["tfidf_lr"]
    vectorizer = TfidfVectorizer(ngram_range=tuple(config["word_ngram_range"]), min_df=config["min_df"])
    start = perf_counter()
    x_train = vectorizer.fit_transform([example.query.summary for example in prepared.train])
    feature_seconds = perf_counter() - start
    x_val = vectorizer.transform([query.summary for query in prepared.validation])
    y_train = [example.grade for example in prepared.train]
    y_val = [prepared.validation_gold[query.odi] for query in prepared.validation]
    primary_seed = prepared.config["supervised_initial_values"]["bert"]["primary_seed"]
    candidates = {
        "M01": (LogisticRegression, config["C_candidates"], {"class_weight": config["class_weight"]}),
        "M02": (LinearSVC, prepared.protocol["svm_C_candidates"], {}),
    }
    models, validation, selection, training = {}, {}, {}, {}
    for method_id, (model_type, values, options) in candidates.items():
        started = perf_counter()
        trials = {}
        for c in sorted(values):
            model = model_type(C=c, random_state=primary_seed, **options)
            model.fit(x_train, y_train)
            predictions = model.predict(x_val).tolist()
            trials[c] = (model, predictions, macro_f1(y_val, predictions))
        scores = {c: result[2] for c, result in trials.items()}
        chosen = best(scores)
        models[method_id], validation[method_id], score = trials[chosen]
        selection[method_id] = {"chosen_C": chosen, "validation_macro_f1": score,
                                "candidate_scores": {str(c): value for c, value in scores.items()},
                                "parameters": effective_parameters(models[method_id])}
        training[method_id] = perf_counter() - started
    return Classical(vectorizer, models, validation, selection,
                     {"tfidf_fit_seconds": feature_seconds, "training_seconds": training,
                      "tfidf_parameters": effective_parameters(vectorizer)})


def prepare_classical(prepared, run_dir, *, load_only=False):
    from pathlib import Path

    import joblib

    from .baseline_inputs import baseline_inputs, matching_baseline_inputs
    from .data import require
    from .io import file_hash, read_json, value_hash, write_json

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / "classical.joblib"
    contract_path = run_dir / "classical_inputs.json"
    if contract_path.is_file():
        contract = read_json(contract_path)
        require(matching_baseline_inputs(prepared, contract, contract.get("sources") == prepared.hashes)
                and contract["artifact_sha256"] == file_hash(path),
                "고전 모델 학습 원천·파일 해시 불일치")
        return joblib.load(path)
    require(not load_only, "고전 모델 학습 입력 기록이 없습니다.")
    model = fit_classical(prepared)
    joblib.dump(model, path, compress=3)
    write_json(contract_path, {"training_inputs_sha256": value_hash(baseline_inputs(prepared)),
                               "artifact_sha256": file_hash(path)})
    return model
