from pathlib import Path
import json, logging, secrets, time
from threading import Lock
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from .models import AnalyzeRequest, ApproveRequest
from .provider import from_env, ProviderError
from .agent import build_graph
from .store import Tracker

log=logging.getLogger("jobagent")
ROOT=Path(__file__).resolve().parent.parent

def create_app(tracker=None, provider=None, loader=None):
    service=FastAPI(title="AI Job Search Agent",version="1.0.0")
    tracker=tracker or Tracker()
    provider=provider or from_env()
    graph=build_graph(tracker,provider,**({"loader":loader} if loader else {}))
    pending={}
    lock=Lock()

    @service.get("/",include_in_schema=False)
    def home(): return FileResponse(ROOT/"app"/"static"/"index.html")

    @service.get("/api/demo")
    def demo(): return json.loads((ROOT/"fixtures"/"demo.json").read_text())

    @service.get("/api/config")
    def config(): return {"provider":provider.name,"external":provider.external}

    @service.post("/api/analyze")
    def analyze(request: AnalyzeRequest):
        ids=[e.id for e in request.candidate.evidence]
        if len(ids)!=len(set(ids)):
            raise HTTPException(422,"ID подтверждений должны быть уникальными.")
        if provider.external and not request.approve_external_model:
            raise HTTPException(403,"Нужно явное согласие на отправку описания вакансии внешней модели.")
        start=time.monotonic()
        try:
            result=graph.invoke({"vacancy":request.vacancy,"candidate":request.candidate,"trace":[]})
        except (ValueError,ProviderError) as e:
            log.info("analysis_rejected type=%s",type(e).__name__)
            raise HTTPException(422,str(e)) from None
        response={
            "vacancy":result["vacancy"].model_dump(),"fingerprint":result["fingerprint"],
            "duplicate":result["duplicate"],"trace":result["trace"],"provider":result["provider"],
            "approval_required":result["approval_required"],
        }
        if not result["duplicate"]:
            response.update(matches=[m.model_dump() for m in result["matches"]],draft=result["draft"])
            token=secrets.token_urlsafe(32)
            with lock:
                now=time.monotonic()
                for k, (created, _) in list(pending.items()):
                    if now-created>1800: pending.pop(k,None)
                if len(pending)>=128: pending.pop(next(iter(pending)))
                # Immutable server-side snapshot, not an arbitrary client draft.
                pending[token]=(now,json.loads(json.dumps(response,ensure_ascii=False)))
            response["approval_token"]=token
        log.info("analysis_complete duplicate=%s nodes=%d elapsed_ms=%d",response["duplicate"],len(response["trace"]),int((time.monotonic()-start)*1000))
        return response

    @service.post("/api/approve")
    def approve(request: ApproveRequest):
        with lock:
            item=pending.get(request.token)
            if not item or time.monotonic()-item[0]>1800:
                pending.pop(request.token,None)
                raise HTTPException(409,"Подтверждение устарело или уже использовано. Выполните анализ ещё раз.")
            saved=tracker.save(item[1])
            pending.pop(request.token,None)
        return {"saved":saved,"duplicate":not saved,"submitted":False,
                "message":"Черновик сохранён локально. Отклик не отправлен." if saved else "Запись уже существует."}

    @service.get("/api/tracker")
    def records(): return tracker.list()

    return service

# uvicorn app.main:create_app --factory binds local only by default.
