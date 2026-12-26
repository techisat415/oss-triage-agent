from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


class TargetFile(BaseModel):
    file_path: str = Field(
        description="Exact relative path in the repository tree, e.g. 'scrape/scrape.go'"
    )
    reason: str = Field(description="Why this file or function needs modification")


class PatchPlan(BaseModel):
    repo_full_name: str
    issue_number: int
    issue_title: str
    feasibility_score: int = Field(
        ge=1, le=10, description="1-10 score of how clear and self-contained the fix is"
    )
    blocker_warnings: List[str] = Field(
        default_factory=list,
        description="Warnings about open PRs, maintainer holds, or missing reproduction details",
    )
    target_files: List[TargetFile] = Field(
        description="Exact repository files likely requiring changes"
    )
    implementation_steps: List[str] = Field(
        description="Ordered, actionable engineering steps to implement the fix"
    )
    verification_command: str = Field(
        description="Exact test command (e.g. 'go test ./scrape/...') to verify the patch"
    )


class ChatRequest(BaseModel):
    repo_size: Literal["small", "medium", "large", "any"] = "any"
    username: str = Field(default="default_dev")
    message: str = Field(min_length=1, max_length=2000)
    repo_full_name: Optional[str] = Field(None, pattern=r"^[\w.-]+/[\w.-]+$")
    language: Optional[str] = Field(None, pattern=r"^[\w+#.-]+$")
    required: list[str] = Field(default_factory=list, max_length=10)
    excluded: list[str] = Field(default_factory=list, max_length=10)
    interests: list[str] = Field(default_factory=list, max_length=10)
    learning: list[str] = Field(default_factory=list, max_length=10)
    difficulty: Literal["beginner", "advanced", "any"] = "any"
    adaptive_weights: bool = False
    top_k: int = Field(5, ge=1, le=5)
    max_per_repo: int = Field(1, ge=1, le=5)
    exclude_repos: list[str] = []
    exclude_issue_ids: list[str] = Field(default_factory=list, max_length=500)
    max_age_days: Optional[int] = Field(None, gt=0, le=3650)
    reset_history: bool = False


class Recommendation(BaseModel):
    github_id: str
    repo_full_name: str
    issue_number: int
    title: str
    labels: list[str]
    stars: int
    final_score: float
    dimensions: dict[str, float]
    relevance: dict = {}
    actionability: dict = {}
    contributions: dict = {}
    explanation: str = ""
    technologies: list[str] = []
    matched_skills: list[str] = []
    summary: str = ""
    matched_terms: list[str] = []
    estimated_difficulty: str
    channels: dict
    issue_url: str
    verification: dict
    provenance: list[str]


class ChatResponse(BaseModel):
    reply: str
    recommendations: list[Recommendation] = []
    diagnostics: dict = {}
    tool_calls_executed: List[str] = Field(default_factory=list)


class Claim(BaseModel):
    text: str = Field(min_length=1)
    evidence: list[str] = Field(min_length=1)


class Modification(TargetFile):
    action: Literal["edit", "create"]
    symbol: Optional[str] = None
    evidence: list[str] = Field(min_length=1)
    expected_change: str = Field(min_length=1)


class GroundedPlan(BaseModel):
    repo_full_name: str
    issue_number: int
    sha: str
    issue_summary: str
    observed: Claim
    expected: str
    hypothesis: Claim
    target_files: list[Modification] = Field(min_length=1)
    implementation_steps: list[Claim] = Field(min_length=1)
    existing_tests: list[str]
    regression_tests: list[str]
    edge_cases: list[str]
    risks: list[str]
    unresolved_questions: list[str]
