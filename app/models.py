from typing import Literal
from pydantic import BaseModel, ConfigDict, Field

class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

class Evidence(Strict):
    id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,48}$")
    title: str = Field(min_length=1, max_length=160)
    text: str = Field(min_length=1, max_length=1600)
    skills: list[str] = Field(min_length=1, max_length=20)
    context: Literal["commercial", "personal", "education", "gap"]
    years: float | None = Field(default=None, ge=0, le=60)

class Candidate(Strict):
    name: str = Field(min_length=1, max_length=80)
    evidence: list[Evidence] = Field(min_length=1, max_length=60)

class Vacancy(Strict):
    title: str = Field(default="", max_length=200)
    url: str = Field(default="", max_length=500)
    description: str = Field(default="", max_length=18000)

class AnalyzeRequest(Strict):
    vacancy: Vacancy
    candidate: Candidate
    approve_external_model: bool = False

class Requirement(Strict):
    id: str
    quote: str
    skill: str
    min_years: int | None = None
    commercial: bool = False
    optional: bool = False

class Match(Strict):
    requirement: Requirement
    status: Literal["confirmed", "missing", "unknown"]
    reason: str
    evidence: list[Evidence] = Field(default_factory=list)

class ApproveRequest(Strict):
    token: str = Field(min_length=20, max_length=100)
    confirmed: Literal[True]
