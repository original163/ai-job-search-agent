"""Vacancy input and optional HH read-only API. No arbitrary URL fetch."""
from hashlib import sha256
from html.parser import HTMLParser
import re
from urllib.parse import urlsplit
import httpx
from .models import Vacancy

HH_HOSTS = {"hh.ru", "www.hh.ru", "samara.hh.ru", "spb.hh.ru", "moscow.hh.ru", "api.hh.ru"}

def hh_id(url: str):
    p = urlsplit(url)
    if p.scheme != "https" or p.netloc not in HH_HOSTS:
        return None
    m = re.fullmatch(r"/vacanc(?:y|ies)/(\d{1,15})/?", p.path)
    return m.group(1) if m else None

class TextExtractor(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts=[]
        self.skip=0
    def handle_starttag(self, tag, attrs):
        if tag in {"script","style"}: self.skip+=1
        if not self.skip and tag in {"p","br","li","h1","h2","h3","div"}: self.parts.append("\n")
    def handle_endtag(self, tag):
        if tag in {"script","style"}: self.skip=max(0,self.skip-1)
        if not self.skip and tag in {"p","li","div","h1","h2","h3"}: self.parts.append("\n")
    def handle_data(self,data):
        if not self.skip: self.parts.append(data)

def hydrate(vacancy: Vacancy) -> Vacancy:
    if vacancy.description:
        return vacancy.model_copy(update={"title":vacancy.title or "Вакансия без названия"})
    ident=hh_id(vacancy.url)
    if not ident:
        raise ValueError("Вставьте описание или ссылку на вакансию HH.ru.")
    try:
        # Fixed origin, no redirects, bounded response (max 1 MiB), no inherited proxy.
        with httpx.Client(timeout=8, follow_redirects=False, trust_env=False) as client:
            with client.stream("GET", "https://api.hh.ru/vacancies/"+ident,
                               headers={"User-Agent":"AIJobSearchAgent/1.0 (read-only demo)"}) as resp:
                resp.raise_for_status()
                raw=b""
                for block in resp.iter_bytes():
                    raw+=block
                    if len(raw)>1_048_576: raise ValueError("Описание слишком велико.")
        import json
        data=json.loads(raw)
        parser=TextExtractor(); parser.feed(data.get("description",""))
        desc="\n".join(x.strip() for x in "".join(parser.parts).splitlines() if x.strip())
        if not desc: raise ValueError("HH не вернул описание.")
        return Vacancy(title=data.get("name","Вакансия")[:200],url="https://hh.ru/vacancy/"+ident, description=desc[:18000])
    except (httpx.HTTPError, ValueError, TypeError, KeyError) as e:
        raise ValueError("Не удалось получить вакансию HH. Вставьте описание вручную.") from e

def fingerprint(v: Vacancy):
    if (ident:=hh_id(v.url)):
        key="hh:"+ident
    else:
        p=urlsplit(v.url)
        # A supplied URL is metadata only; strip query/fragment in identity.
        if p.scheme in ("https","http") and p.netloc and not p.username:
            key="url:"+p.scheme.lower()+"://"+p.netloc.lower()+p.path.rstrip("/")
        else:
            key="text:"+" ".join((v.title+" "+v.description).casefold().split())
    return sha256(key.encode()).hexdigest()
