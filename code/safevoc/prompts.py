"""Build prompts from the frozen templates and a single shared retrieval cache."""
import math
import re
from random import Random
from time import perf_counter

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from .data import EVALUATION_COHORTS, PACKAGE, require
from .io import canonical, file_hash, value_hash
from .parsing import allowed_codes

CONDITIONS = {
    "zero_shot": "zero_shot.txt",
    "few_shot_8": "few_shot_8.txt",
    "few_shot_8_plus_rag_3": "few_shot_8_rag_3.txt",
}
MARKERS = re.compile(r"\{\{([A-Z0-9_]+)\}\}")


def _read_frozen(prepared, name):
    path = prepared.root / PACKAGE / name
    require(file_hash(path) == prepared.hashes[path.relative_to(prepared.root).as_posix()],
            f"동결 프롬프트·규칙 해시 불일치 ({name})")
    with path.open(encoding="utf-8", newline="") as stream:
        return stream.read()


class Prompts:
    def __init__(self, prepared):
        import tiktoken

        self.rules = _read_frozen(prepared, "01a_LLM_Frozen_Rules.txt")
        self.rubric_hash = prepared.release["rubric_sha256"]
        self.rules_hash = prepared.hashes[(PACKAGE / "01a_LLM_Frozen_Rules.txt").as_posix()]
        self.codes = allowed_codes(self.rules)
        self.templates = {}
        for condition, filename in CONDITIONS.items():
            template = _read_frozen(prepared, f"prompts/{filename}")
            start = template.index("## 판정 대상과 순서")
            ending = "제공된 코드 밖의 새 코드를 만들지 않는다."
            end = template.index(ending, start) + len(ending)
            self.templates[condition] = template[:start] + self.rules.rstrip("\r\n") + template[end:]
        self.examples = {example.query.odi: example for example in prepared.train}
        for example in self.examples.values():
            parts = example.rule_code.split("|")
            require(parts == sorted(set(parts)) and all(self.codes.get(part) == example.grade for part in parts),
                    f"참고 사례의 승인 코드 불일치 (ODI {example.query.odi})")
        self.fixed_ids = prepared.splits["fixed"]
        self.rag_ids = prepared.splits["rag"]
        self.top_k = prepared.config["retrieval"]["top_k"]
        start = perf_counter()
        self.vectorizer = TfidfVectorizer()
        self.vectorizer.fit([example.query.summary for example in prepared.train])
        self.pool = self.vectorizer.transform([self.examples[odi].query.summary for odi in self.rag_ids])
        self.index_seconds = perf_counter() - start
        self.cache = {}
        token_config = prepared.protocol["token_estimate"]
        self.tokenizer = tiktoken.get_encoding(token_config["encoding"])
        self.margin = token_config["margin"]
        self.methods = {row["method_id"]: row for row in prepared.plan["methods"]
                        if row["condition"] in CONDITIONS}
        self.models = {row["family"]: row for row in prepared.config["models"]}
        for row in self.methods.values():
            require(row["backend_id"] == self.models[row["family"]]["model_id"], "방법과 실행 설정의 모델 ID 불일치")
        self.allowed_queries = {cohort: set(prepared.splits[cohort])
                                for cohort in ("validation", *EVALUATION_COHORTS)}
        self._authorized_evaluation = None

    def authorize_evaluation(self, prepared, run_dir):
        from .freeze import verify_lock

        verify_lock(prepared, run_dir)
        self._authorized_evaluation = (prepared, run_dir)

    def retrieval(self, query, candidates=None):
        candidates = self.rag_ids if candidates is None else tuple(candidates)
        key = (query.odi, value_hash(query.summary), candidates)
        if key not in self.cache:
            started = perf_counter()
            ranked = []
            if candidates:
                indexes = [self.rag_ids.index(odi) for odi in candidates]
                similarities = cosine_similarity(self.vectorizer.transform([query.summary]), self.pool[indexes])[0]
                ranked = sorted(zip(candidates, similarities), key=lambda pair: (-pair[1], pair[0]))[:self.top_k]
            self.cache[key] = {"neighbors": [{"odi": odi, "similarity": float(score),
                                              "summary_hash": value_hash(self.examples[odi].query.summary)}
                                             for odi, score in ranked],
                               "index_search_seconds": perf_counter() - started}
        return self.cache[key]["neighbors"]

    def build(self, method_id, query, cohort):
        if cohort in EVALUATION_COHORTS:
            require(self._authorized_evaluation is not None, "평가 프롬프트는 ⑦ 검증 잠금 뒤에만 조립합니다.")
        require(query.odi in self.allowed_queries[cohort], f"프롬프트 대상이 {cohort} 코호트 밖입니다.")
        return self._assemble(method_id, query)

    def build_stage2(self, method_id, query, received, training_dates):
        # The original index and fixed eight remain frozen; constrain the candidate set before ranking.
        candidates = tuple(odi for odi in self.rag_ids if received is not None
                           and training_dates.get(odi) is not None and training_dates[odi] < received)
        request = self._assemble(method_id, query, candidates=candidates)
        return {**request, "query_date_received": received.isoformat() if received else None,
                "neighbors": [{**neighbor, "date_received": training_dates[neighbor["odi"]].isoformat()}
                              for neighbor in request["neighbors"]]}

    def _assemble(self, method_id, query, *, candidates=None):
        method = self.methods[method_id]
        template, marker, suffix = self.templates[method["condition"]].partition("{{SUMMARY}}")
        require(marker and not suffix.strip(), "이번 summary를 별도 사용자 메시지로 보낼 수 없는 템플릿입니다.")
        fixed = self.fixed_ids if "{{FIXED_EXAMPLES_8}}" in template else ()
        neighbors = self.retrieval(query, candidates) if "{{RETRIEVED_EXAMPLES_3}}" in template else ()
        if candidates is not None and "{{RETRIEVED_EXAMPLES_3}}" in template:
            template = template.replace("검색 참고 사례 3개:", f"검색 참고 사례 {len(neighbors)}개:")
        examples = {"FIXED_EXAMPLES_8": fixed, "RETRIEVED_EXAMPLES_3": [row["odi"] for row in neighbors]}

        def replace(reference):
            ids = examples[reference[1]]
            return "\n".join(canonical(self.examples[odi].model_example()) for odi in ids)

        instructions = MARKERS.sub(replace, template)
        messages = [{"role": "system", "content": instructions}, {"role": "user", "content": query.summary}]
        token_count = sum(len(self.tokenizer.encode_ordinary(message["content"])) for message in messages)
        return {"method_id": method_id, "odi": query.odi, "messages": messages,
                "family": method["family"], "condition": method["condition"],
                "input_tokens_estimate": math.ceil(token_count * self.margin),
                "prompt_sha256": value_hash(messages), "rules_sha256": self.rules_hash,
                "rubric_sha256": self.rubric_hash, "fixed_ids": list(fixed), "neighbors": list(neighbors)}


def pilot_queries(prepared):
    rng = Random(prepared.protocol["pilot_seed"])
    queries = sorted(prepared.validation, key=lambda query: query.odi)
    return tuple(rng.sample(queries, prepared.protocol["pilot_size"]))
