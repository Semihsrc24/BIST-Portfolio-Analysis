"""Cross-sectional ranking endpoints: V4 (primary 2-week) and V3 (experimental 60-min)."""
from fastapi import APIRouter, HTTPException, Query

from ..services.ranking_service import (RankingUnavailable, get_models_status,
                                        get_v3_rankings, get_v4_rankings,
                                        get_v4_symbol_ranking)

router = APIRouter(prefix="/rankings", tags=["rankings"])


@router.get("/status")
def rankings_status():
    return get_models_status()


@router.get("/v4")
def rankings_v4(
    top: int = Query(default=20, ge=1, le=150),
    universe: str = Query(default="liquid", pattern="^(liquid|bist30|all)$"),
):
    try:
        return get_v4_rankings(top=top, universe=universe)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.get("/v4/{symbol}")
def rankings_v4_symbol(symbol: str):
    try:
        return get_v4_symbol_ranking(symbol)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.get("/v3")
def rankings_v3(
    top: int = Query(default=15, ge=1, le=150),
    universe: str = Query(default="liquid", pattern="^(liquid|bist30|all)$"),
):
    try:
        return get_v3_rankings(top=top, universe=universe)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
