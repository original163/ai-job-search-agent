"""LangGraph state machine: intake → duplicate → extract → retrieval → draft."""
import os
# No inherited telemetry sinks or automatic cloud traces.
os.environ["LANGSMITH_TRACING"]="false"
os.environ["LANGCHAIN_TRACING_V2"]="false"
from typing import TypedDict
import re
from langgraph.graph import StateGraph, START, END
from .models import Candidate, Requirement, Vacancy
from .intake import hydrate, fingerprint
from .retrieval import skills_in, verify, search_evidence
from .provider import ProviderError

class State(TypedDict, total=False):
    vacancy: Vacancy
    candidate: Candidate
    fingerprint: str
    duplicate: bool
    rows: list
    requirements: list
    matches: list
    draft: str
    trace: list
    provider: str
    approval_required: bool

def derive_requirements(rows, desc):
    result=[]
    seen=set()
    for row in rows:
        quote=row["quote"]
        if quote not in desc: continue
        low=quote.casefold()
        # If alternative stacks are mentioned, don't claim all are required.
        skills=skills_in(quote)
        if len(skills)>1 and re.search(r"\s(?:или|or)\s",low):
            skills=["other"]
        years=re.search(r"(?:от\s+|минимум\s+|не менее\s+|at least\s+)?(\d{1,2})\s*(?:\+\s*)?(?:лет|года|год|years?)",low)
        commercial=bool(re.search(r"коммерческ|commercial|professional",low))
        for skill in skills:
            signature=(quote,skill)
            if signature in seen: continue
            seen.add(signature)
            result.append(Requirement(id=f"R{len(result)+1:02d}",quote=quote,skill=skill,
                                      min_years=int(years.group(1)) if years else None,
                                      commercial=commercial,optional=row["optional"]))
            if len(result)>=35: return result
    return result

def make_draft(title, candidate, matches):
    positive=[]
    seen=set()
    for m in matches:
        if m.status!="confirmed": continue
        for e in m.evidence:
            if e.id in seen: continue
            seen.add(e.id)
            context={"commercial":"Коммерческий опыт","personal":"Личный проект","education":"Учебная практика"}[e.context]
            positive.append(f"• {context}: {e.text} [{e.id}]")
    gap=[m.requirement.skill for m in matches if m.status!="confirmed" and not m.requirement.optional and m.requirement.skill!="other"]
    lines=[f"Здравствуйте! Меня заинтересовала вакансия «{title}»."]
    if positive: lines += ["Могу рассказать о следующем опыте:", *positive]
    else: lines+=["Буду рад обсудить мой опыт и соответствие требованиям."]
    if gap:
        lines.append("По требованиям "+", ".join(dict.fromkeys(gap))+" пока не могу подтвердить полное соответствие.")
    lines.append(f"Готов обсудить детали.\n{candidate.name}")
    return "\n\n".join(lines)

def build_graph(tracker, provider, loader=hydrate):
    def trace(state, name):
        return state.get("trace",[])+[name]
    def intake(state):
        v=loader(state["vacancy"])
        return {"vacancy":v,"fingerprint":fingerprint(v),"trace":trace(state,"intake")}
    def dedup(state):
        return {"duplicate":tracker.exists(state["fingerprint"]),"trace":trace(state,"duplicate_check")}
    def extract(state):
        rows=provider.extract(state["vacancy"].description)
        reqs=derive_requirements(rows,state["vacancy"].description)
        if not reqs: raise ProviderError("Не удалось выделить требования. Вставьте структурированное описание.")
        return {"requirements":reqs,"trace":trace(state,"extract_requirements")}
    def retrieve(state):
        skills=provider.plan(state["requirements"])
        docs={skill:search_evidence(state["candidate"],skill,limit=60) for skill in skills}
        matches=[verify(r,state["candidate"],retriever=lambda c,q,limit=60:docs.get(q,[])) for r in state["requirements"]]
        return {"matches":matches,"trace":trace(state,"search_evidence_and_verify")}
    def draft(state):
        return {"draft":make_draft(state["vacancy"].title,state["candidate"],state["matches"]),
                "approval_required":True,"trace":trace(state,"draft_review"),"provider":provider.name}
    def duplicate(state):
        return {"approval_required":False,"trace":trace(state,"duplicate_blocked"),"provider":provider.name}
    graph=StateGraph(State)
    for name,node in [("intake",intake),("dedup",dedup),("extract",extract),("retrieve",retrieve),("draft",draft),("duplicate",duplicate)]:
        graph.add_node(name,node)
    graph.add_edge(START,"intake")
    graph.add_edge("intake","dedup")
    graph.add_conditional_edges("dedup",lambda s:"duplicate" if s["duplicate"] else "extract",["duplicate","extract"])
    graph.add_edge("extract","retrieve")
    graph.add_edge("retrieve","draft")
    graph.add_edge("draft",END)
    graph.add_edge("duplicate",END)
    return graph.compile()
