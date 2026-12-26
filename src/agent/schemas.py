from __future__ import annotations
from typing import Literal, List, Optional
from pydantic import BaseModel, Field

class TargetFile(BaseModel):
    file_path: str = Field(description="Exact relative path in the repository tree, e.g. 'scrape/scrape.go'")
    reason: str = Field(description="Why this file or function needs modification")

class PatchPlan(BaseModel):
    repo_full_name: str
    issue_number: int
    issue_title: str
    feasibility_score: int = Field(ge=1, le=10, description="1-10 score of how clear and self-contained the fix is")
    blocker_warnings: List[str] = Field(
        default_factory=list,
        description="Warnings about open PRs, maintainer holds, or missing reproduction details",
    )
    target_files: List[TargetFile] = Field(description="Exact repository files likely requiring changes")
    implementation_steps: List[str] = Field(description="Ordered, actionable engineering steps to implement the fix")
    verification_command: str = Field(description="Exact test command (e.g. 'go test ./scrape/...') to verify the patch")

class ChatRequest(BaseModel):
    repo_size: Literal["small","medium","large","any"] = "medium"
    username: str = Field(default="default_dev")
    message: str
    reset_history: bool = False

class ChatResponse(BaseModel):
    reply: str
    tool_calls_executed: List[str] = Field(default_factory=list)

class Claim(BaseModel):
    text:str=Field(min_length=1)
    evidence:list[str]=Field(min_length=1)

class Modification(TargetFile):
    action:Literal["edit","create"]
    symbol:Optional[str]=None
    evidence:list[str]=Field(min_length=1)
    expected_change:str=Field(min_length=1)

class GroundedPlan(BaseModel):
    repo_full_name:str
    issue_number:int
    sha:str
    issue_summary:str
    observed:Claim
    expected:str
    hypothesis:Claim
    target_files:list[Modification]=Field(min_length=1)
    implementation_steps:list[Claim]=Field(min_length=1)
    existing_tests:list[str]
    regression_tests:list[str]
    edge_cases:list[str]
    risks:list[str]
    unresolved_questions:list[str]
