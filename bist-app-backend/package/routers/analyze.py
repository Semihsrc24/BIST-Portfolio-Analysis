from fastapi import APIRouter, HTTPException

from ..schemas import AnalyzeResponse, RankingResponse
from ..services.analysis_service import analyze_symbol

router = APIRouter(prefix="/analyze", tags=["analyze"])


@router.get("/{symbol}", response_model=RankingResponse | AnalyzeResponse)
def analyze_stock(symbol: str):
    try:
        return analyze_symbol(symbol)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail="Sembol için yeterli işlem verisi yok") from exc
