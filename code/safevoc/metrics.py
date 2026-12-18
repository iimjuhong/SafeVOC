"""The fixed four labels, Wilson intervals and grade-stratified paired bootstrap."""
from statistics import NormalDist

import numpy as np

GRADES = (1, 2, 3, 4)
PREDICTIONS = (*GRADES, 0, -1)
TIE_TOLERANCE = 1e-12


def _vectors(gold, pred):
    gold, pred = np.asarray(gold), np.asarray(pred)
    if gold.ndim != 1 or gold.shape != pred.shape or gold.size == 0:
        raise ValueError("정답과 예측 벡터 길이가 같아야 합니다.")
    if gold.dtype.kind not in "iu" or pred.dtype.kind not in "iu":
        raise ValueError("정답과 평가용 예측은 정수여야 합니다.")
    if not np.isin(gold, GRADES).all() or not np.isin(pred, PREDICTIONS).all():
        raise ValueError("정답 또는 예측 등급 범위 오류")
    return gold, pred


def _f1(gold, pred):
    truth = gold[..., None] == GRADES
    guess = pred[..., None] == GRADES
    twice_hits = 2 * (truth & guess).sum(axis=-2)
    denominator = truth.sum(axis=-2) + guess.sum(axis=-2)
    return np.divide(twice_hits, denominator, out=np.zeros_like(denominator, dtype=float),
                     where=denominator != 0)


def macro_f1(gold, pred):
    gold, pred = _vectors(gold, pred)
    return float(_f1(gold, pred).mean())


def rate(hits, n, wilson=False):
    hits, n = int(hits), int(n)
    result = {"hits": hits, "n": n, "value": hits / n if n else None}
    if wilson:
        result["ci95"] = None
        if n:
            z = NormalDist().inv_cdf(0.975)
            p = hits / n
            denominator = 1 + z*z/n
            center = (p + z*z/(2*n)) / denominator
            radius = z * np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / denominator
            result["ci95"] = [float(max(0, center-radius)), float(min(1, center+radius))]
    return result


def classification(gold, pred):
    gold, pred = _vectors(gold, pred)
    f1 = _f1(gold, pred)
    high = gold >= 3
    predicted_high = pred >= 3
    exact_four = gold == 4
    matrix = [[int(((gold == grade) & (pred == output)).sum()) for output in PREDICTIONS]
              for grade in GRADES]
    return {"n": int(len(gold)), "macro_f1": float(f1.mean()),
            "per_grade_f1": {str(g): float(f1[i]) for i, g in enumerate(GRADES)},
            "recall_grade4": rate((exact_four & (pred == 4)).sum(), exact_four.sum(), wilson=True),
            "recall_high_risk": rate((high & predicted_high).sum(), high.sum(), wilson=True),
            "high_risk_false_alarm": rate((~high & predicted_high).sum(), (~high).sum()),
            "valid_output": rate(np.isin(pred, GRADES).sum(), len(gold)),
            "abstain": int((pred == 0).sum()), "invalid": int((pred == -1).sum()),
            "confusion": {"truth": list(GRADES), "prediction": [1, 2, 3, 4, "ABSTAIN", "INVALID"],
                          "counts": matrix}}


def best(scores):
    maximum = max(scores.values())
    return min(key for key, score in scores.items() if maximum - score <= TIE_TOLERANCE)


def representatives(plan, scores):
    return {name: best({key: scores[key] for key in plan["comparison_policy"][pool]})
            for name, pool in (("llm", "LLM_pool"), ("baseline", "baseline_pool"))}


def _interval(draws):
    return np.percentile(draws, [2.5, 97.5]).tolist()


def paired(gold, vectors, pairs, *, seed, resamples):
    gold = np.asarray(gold)
    rng = np.random.default_rng(seed)
    strata = [np.flatnonzero(gold == grade) for grade in GRADES]
    draws = np.concatenate([rng.choice(stratum, size=(resamples, len(stratum)), replace=True)
                            for stratum in strata if stratum.size], axis=1)
    metrics, bootstrap = {}, {}
    for key, predictions in vectors.items():
        metrics[key] = classification(gold, predictions)
        bootstrap[key] = _f1(gold[draws], np.asarray(predictions)[draws]).mean(axis=1)
        metrics[key]["macro_f1_ci95"] = _interval(bootstrap[key])
    differences = [{"a": a, "b": b, "delta": metrics[a]["macro_f1"] - metrics[b]["macro_f1"],
                    "ci95": _interval(bootstrap[a] - bootstrap[b])} for a, b in pairs]
    return {"resamples": resamples, "seed": seed, "methods": metrics, "differences": differences}
