"""schemas.py - Pydantic models used for validated, structured output (Tasks 4-9).

Validators here are what the retry loop in llm_client.get_structured() sends back
to the model when its JSON is wrong. Pass extra info with model_validate(..., context={...}).
"""
from typing import Any, Dict, List, Literal, Optional

from pydantic import (BaseModel, Field, ValidationInfo, field_validator,
                      model_validator)

Label = Literal["positive", "neutral", "negative"]
TOL = 0.01  # invoice arithmetic tolerance


# ---------------------------------------------------------------- Task 4 / 6
class NoteSummary(BaseModel):
    """Messy notes -> JSON (Task 4 transformation)."""
    title: str = Field(min_length=3)
    summary: str = Field(min_length=10)
    action_items: List[str]


class SentimentResult(BaseModel):
    """Sentiment as a Pydantic model (Task 6)."""
    label: Label
    confidence: float = Field(ge=0, le=1)
    reasons: List[str] = Field(min_length=1, max_length=3)


class SimpleAnswer(BaseModel):
    """Tiny schema used for the 20-run JSON reliability test (Task 4)."""
    city: str
    country: str
    population_millions: float = Field(gt=0)
    famous_for: List[str] = Field(min_length=1)


# -------------------------------------------------------------------- Task 7
class ReplyOptions(BaseModel):
    """WhatsApp Reply Assistant."""
    incoming_sentiment: Label
    replies: List[str] = Field(min_length=3, max_length=3)

    @field_validator("replies")
    @classmethod
    def not_empty(cls, v):
        if any(not r.strip() for r in v):
            raise ValueError("replies must not be empty strings")
        return v


class DatasetRows(BaseModel):
    """JSON Generator: a validated array of row objects.
    context={'n': 5} makes the row count a hard rule."""
    rows: List[Dict[str, Any]]

    @field_validator("rows")
    @classmethod
    def check_rows(cls, v, info: ValidationInfo):
        n = (info.context or {}).get("n")
        if n is not None and len(v) != n:
            raise ValueError(f"expected exactly {n} rows but got {len(v)}")
        if not v:
            raise ValueError("rows must not be empty")
        keys = set(v[0].keys())
        for i, row in enumerate(v):
            if set(row.keys()) != keys:
                raise ValueError(f"row {i} has different keys than row 0 (keep all rows consistent)")
        return v


class MCQ(BaseModel):
    """Quiz Maker question: 4 options, correct_index 0-3, explanation."""
    question: str = Field(min_length=5)
    options: List[str] = Field(min_length=4, max_length=4)
    correct_index: int = Field(ge=0, le=3)
    explanation: str = Field(min_length=5)

    @field_validator("options")
    @classmethod
    def unique_options(cls, v):
        if len({o.strip().lower() for o in v}) != 4:
            raise ValueError("the 4 options must be different from each other")
        return v


class Quiz(BaseModel):
    questions: List[MCQ]

    @field_validator("questions")
    @classmethod
    def check_count(cls, v, info: ValidationInfo):
        n = (info.context or {}).get("n")
        if n is not None and len(v) != n:
            raise ValueError(f"expected exactly {n} questions but got {len(v)}")
        return v


# -------------------------------------------------------------------- Task 8
class Scene(BaseModel):
    number: int = Field(ge=1)
    text: str = Field(min_length=10, description="2-3 sentences of the story for this scene")
    visual: str = Field(min_length=5, description="what the picture shows")


class Story(BaseModel):
    title: str
    character_description: str = Field(min_length=20,
        description="fixed look of the main character, reused in every image prompt")
    scenes: List[Scene] = Field(min_length=3, max_length=4)


class ImagePrompts(BaseModel):
    """One image prompt per scene. context={'n':3,'character':'...'} enforces
    'same character description in every prompt'."""
    prompts: List[str]

    @field_validator("prompts")
    @classmethod
    def check_prompts(cls, v, info: ValidationInfo):
        ctx = info.context or {}
        n, ch = ctx.get("n"), ctx.get("character")
        if n is not None and len(v) != n:
            raise ValueError(f"expected exactly {n} prompts but got {len(v)}")
        if ch:
            for i, p in enumerate(v):
                if ch.lower() not in p.lower():
                    raise ValueError(
                        f"prompt {i+1} must contain the character description word-for-word: '{ch}'")
        return v


# -------------------------------------------------------------------- Task 9
class LineItem(BaseModel):
    description: str
    quantity: float
    unit_price: float
    amount: float


class Invoice(BaseModel):
    vendor: str = Field(min_length=1)
    number: str = Field(min_length=1)
    date: str = Field(min_length=4, description="as printed, ideally YYYY-MM-DD")
    currency: str = Field(min_length=1, max_length=5)
    line_items: List[LineItem] = Field(min_length=1)
    subtotal: float
    tax: float
    total: float

    @model_validator(mode="after")
    def arithmetic(self):
        s = sum(li.amount for li in self.line_items)
        if abs(s - self.subtotal) > TOL:
            raise ValueError(f"line item amounts sum to {s:.2f} but subtotal is {self.subtotal:.2f}")
        if abs(self.subtotal + self.tax - self.total) > TOL:
            raise ValueError(
                f"subtotal + tax = {self.subtotal + self.tax:.2f} but total is {self.total:.2f}")
        return self


def strict_schema(schema: dict) -> dict:
    """Make a Pydantic JSON schema acceptable for strict structured-output modes:
    additionalProperties=false and every property required (recursively)."""
    def walk(node):
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                node["additionalProperties"] = False
                node["required"] = list(node["properties"].keys())
            for v in node.values():
                walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    import copy
    s = copy.deepcopy(schema)
    walk(s)
    return s
