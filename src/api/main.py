import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Request

from src.api import service
from src.api.schemas import GroupStats, Health, PredictIn, PredictOut, TopFeaturesOut

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    service.load()
    yield


app = FastAPI(title="US Accidents • Оценка влияния ДТП", lifespan=lifespan)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000
    logger.info(
        "%s %s -> %d (%.1f мс)",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    return response


@app.get("/health", response_model=Health)
def health():
    return service.health()


@app.get("/groups/{name}/stats", response_model=GroupStats)
def group_stats(name: str):
    stats = service.group_stats(name)
    if stats is None:
        raise HTTPException(404, f"Группа '{name}' не найдена")
    return stats


@app.get("/features/top", response_model=TopFeaturesOut)
def top_features(limit: int = Query(default=10, ge=1, le=100)):
    return service.top_features(limit=limit)


@app.post("/predict", response_model=PredictOut)
def predict(item: PredictIn):
    if not service.model_ready():
        raise HTTPException(
            503,
            "Модель не загружена, см. README, раздел «Данные»",
        )
    return service.predict(item)
