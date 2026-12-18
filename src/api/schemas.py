from datetime import date
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class Health(BaseModel):
    status: str
    model_loaded: bool
    rows: int
    model_version: str


class GroupStats(BaseModel):
    group: str
    count: int
    median_target: float | None
    mean_target: float | None
    missing_share: float


class FeatureImportance(BaseModel):
    name: str
    importance: float


class TopFeaturesOut(BaseModel):
    features: list[FeatureImportance]


class PredictIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    city: Literal["москва", "санкт-петербург", "прочие"]
    created_at: date
    area: float = Field(gt=0, le=1000)
    text: str = Field(min_length=1, max_length=5000)


class PredictOut(BaseModel):
    prediction: float
    model_version: str
