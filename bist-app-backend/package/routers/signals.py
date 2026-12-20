from concurrent.futures import ThreadPoolExecutor

from fastapi import APIRouter, HTTPException

from ..services.analysis_service import analyze_symbol, load_model_assets
from .market import BIST30_SYMBOLS

router = APIRouter(prefix="/signals", tags=["signals"])


def signal(symbol):
    try:
        result = analyze_symbol(symbol)
    except ValueError:
        return None
    result["symbol"] = symbol
    if result["model_mode"] != "ranking":
        result["buy_probability"] = result.pop("up_probability")
        result.pop("reasons")
    snapshot = result.pop("kap", None)
    result["kap_applied"] = bool(snapshot and snapshot["applied"])
    return result


@router.get("/all")
def get_all_signals():
    load_model_assets()
    with ThreadPoolExecutor(max_workers=6) as executor:
        rows = list(executor.map(signal, BIST30_SYMBOLS))
    available = [row for row in rows if row]
    if not available:
        raise HTTPException(status_code=503, detail="Sinyal verisi bulunamadı")
    # Never rank archive or stale results alongside a more recent session.
    latest = max(row["as_of"] for row in available)
    signals = [row for row in available if row["as_of"] == latest]
    if signals[0].get("model_mode") == "ranking":
        # One shared universe for every stock, including those outside the Liquid-100.
        signals.sort(key=lambda row: row["all_rank"])
    else:
        signals.sort(key=lambda row: row["buy_probability"], reverse=True)
    unavailable = [s for s, row in zip(BIST30_SYMBOLS, rows) if not row or row["as_of"] != latest]
    return {"signals": signals, "count": len(signals), "as_of": latest, "unavailable": unavailable}
