"""Standalone read-only MCP tool server. No approval or submission tools."""
from mcp.server.fastmcp import FastMCP
from .models import Candidate, Vacancy
from .retrieval import search_evidence
from .intake import fingerprint

mcp=FastMCP("job-search-evidence")

@mcp.tool()
def retrieve_evidence(candidate: dict, query: str, limit: int = 5) -> list[dict]:
    """Read candidate-provided evidence, rank matching local fragments and return source IDs."""
    c=Candidate.model_validate(candidate)
    return [d.model_dump() for d in search_evidence(c, query, max(1,min(10,limit)))]

@mcp.tool()
def vacancy_identity(vacancy: dict) -> str:
    """Compute stable local identity from pasted metadata or description. Does not fetch URL."""
    return fingerprint(Vacancy.model_validate(vacancy))

if __name__=="__main__":
    mcp.run(transport="stdio")
