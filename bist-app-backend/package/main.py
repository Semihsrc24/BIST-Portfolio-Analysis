from contextlib import asynccontextmanager
import asyncio
import os
from pathlib import Path
from fastapi.staticfiles import StaticFiles
from fastapi import FastAPI
from fastapi.responses import JSONResponse
from .services.analysis_service import ModelUnavailable
from .services.ranking_service import RankingUnavailable

from .db import Base, engine
from . import models
from .routers.auth import router as auth_router
from .routers.portfolio import router as portfolio_router
from .routers.market import router as market_router
from .routers.favorites import router as favorites_router
from .routers.news import router as news_router
from .routers.analyze import router as analyze_router
from .routers.alarms import router as alarms_router
from .routers.signals import router as signals_router
from .routers.rankings import router as rankings_router
from .alarm_scheduler import alarm_scheduler_loop


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(bind=engine)
    if os.getenv("BIST_OFFLINE") == "1":
        yield
        return
    task = asyncio.create_task(alarm_scheduler_loop())
    try:
        yield
    finally:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass


app = FastAPI(title="BIST Mobile Backend", lifespan=lifespan)


@app.exception_handler(ModelUnavailable)
@app.exception_handler(RankingUnavailable)
async def model_unavailable(request, exc):
    return JSONResponse(status_code=503, content={"detail": "Model hazır değil. Önce eğitimi çalıştırın."})


app.include_router(auth_router)
app.include_router(portfolio_router)
app.include_router(market_router)
app.include_router(favorites_router)
app.include_router(news_router)
app.include_router(analyze_router)
app.include_router(alarms_router)
app.include_router(signals_router)
app.include_router(rankings_router)


@app.get("/health")
def health():
    return {"ok": True}


if os.getenv("BIST_SERVE_WEB") == "1":
    web_dir = Path(__file__).resolve().parents[2] / "bist_mobile_app/build/web"
    app.mount("/", StaticFiles(directory=web_dir, html=True), name="web")
else:
    app.get("/")(health)
