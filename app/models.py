"""Pydantic request/response schemas with validation."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator

MAX_TEXT_CHARS = 500_000


class DocumentCreate(BaseModel):
    title: str = Field(..., min_length=1, max_length=200)
    text: str = Field(..., min_length=50, max_length=MAX_TEXT_CHARS)

    @field_validator("title", "text")
    @classmethod
    def _strip(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("must not be blank")
        return value


class AskRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=500)
    top_k: int = Field(default=3, ge=1, le=10)


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=50, max_length=MAX_TEXT_CHARS)
    summary_sentences: int = Field(default=3, ge=1, le=10)
    keyword_count: int = Field(default=10, ge=1, le=30)
