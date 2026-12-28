"""Local retrieval and conservative evidence verification. No external indexing."""
import re
from collections import Counter
from .models import Candidate, Evidence, Match, Requirement

ALIASES = {
    "python": ("python", "питон"),
    "fastapi": ("fastapi", "fast api"),
    "langgraph": ("langgraph", "lang graph"),
    "langchain": ("langchain", "lang chain"),
    "mcp": ("mcp", "model context protocol"),
    "rag": ("rag", "retrieval augmented generation", "retrieval-augmented generation"),
    "llm": ("llm", "языковые модели", "языковых моделей", "openai api"),
    "agents": ("ai agents", "ai-агент", "ии-агент", "агент", "agentic"),
    "tool calling": ("tool calling", "function calling", "вызов инструментов"),
    "evals": ("evals", "evaluation", "оценка качества", "оценки качества"),
    "postgresql": ("postgresql", "postgres"),
    "sqlite": ("sqlite",),
    "docker": ("docker",),
    "kubernetes": ("kubernetes", "k8s"),
    "redis": ("redis",),
    "rest api": ("rest api", "rest/api", "restful", "rest/g"),
    "sql": ("sql",),
    "git": ("git", "gitflow"),
    "ci/cd": ("ci/cd", "ci cd", "непрерывная интеграция"),
    "tests": ("тестирование", "тестов", "pytest", "unit tests", "юнит-тест"),
    "typescript": ("typescript", "ts"),
    "javascript": ("javascript", "js"),
    "react": ("react",),
    "swift": ("swift",),
    "ios": ("ios",),
    "security": ("guardrails", "безопасность", "prompt injection", "защита данных"),
    "asyncio": ("asyncio", "асинхронный", "async/await"),
    "observability": ("observability", "мониторинг", "логирование", "метрики"),
}

def normalized(text: str) -> str:
    return " ".join(text.casefold().replace("ё", "е").split())

def tokens(text: str) -> set[str]:
    return set(re.findall(r"[\w+#./-]+", normalized(text)))

def has_alias(text, alias):
    return re.search(r"(?<![\w])" + re.escape(alias) + r"(?![\w])", text) is not None

def skills_in(text: str) -> list[str]:
    val = normalized(text)
    found = [k for k, synonyms in ALIASES.items() if any(
        has_alias(val, a) or (a in ("агент", "ai-агент", "ии-агент", "юнит-тест") and a in val)
        for a in synonyms)]
    if not found:
        return ["other"]
    return found

def canonical_skill(skill: str):
    s = normalized(skill)
    for k, aliases in ALIASES.items():
        if s == k or s in aliases:
            return k
    return s

def search_evidence(candidate: Candidate, query: str, limit: int = 5) -> list[Evidence]:
    query_tokens = tokens(query)
    skill = canonical_skill(query)
    scored = []
    for doc in candidate.evidence:
        explicit = {canonical_skill(s) for s in doc.skills}
        overlap = len(query_tokens & tokens(doc.title + " " + doc.text + " " + " ".join(doc.skills)))
        score = 20 * (skill in explicit) + overlap
        if score:
            scored.append((score, doc.id, doc))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [d for _, _, d in scored[:limit]]

def verify(req: Requirement, candidate: Candidate, retriever=search_evidence) -> Match:
    docs = retriever(candidate, req.skill, limit=60)
    if req.skill == "other":
        return Match(requirement=req, status="unknown", reason="Требуется ручная оценка.")
    tagged = [d for d in docs if req.skill in {canonical_skill(s) for s in d.skills}]
    good = [d for d in tagged if d.context != "gap"
            and (not req.commercial or d.context == "commercial")
            and (req.min_years is None or (d.years is not None and d.years >= req.min_years))]
    gaps = [d for d in tagged if d.context == "gap"]
    if good:
        return Match(requirement=req, status="confirmed", reason="Есть явное подтверждение навыка и условий (не независимая верификация).", evidence=good[:3])
    if gaps and not any(d.context != "gap" for d in tagged):
        return Match(requirement=req, status="missing", reason="В профиле прямо отмечен пробел.", evidence=gaps[:2])
    if tagged:
        return Match(requirement=req, status="unknown", reason="Навык упомянут, но нужный стаж или коммерческий контекст не подтверждён.", evidence=tagged[:3])
    return Match(requirement=req, status="unknown", reason="Нет достаточных подтверждений в предоставленном профиле.")
