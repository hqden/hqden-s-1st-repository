from datetime import datetime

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
    model_config = ConfigDict(
        extra="forbid", str_strip_whitespace=True, allow_inf_nan=False
    )
    start: datetime
    latitude: float = Field(ge=-90, le=90)
    longitude: float = Field(ge=-180, le=180)
    temperature: float = Field(ge=-150, le=150)
    visibility: float = Field(ge=0, le=250)
    description: str = Field(min_length=1, max_length=5000)


class PredictOut(BaseModel):
    prediction: int
    model_version: str
    impact: str
