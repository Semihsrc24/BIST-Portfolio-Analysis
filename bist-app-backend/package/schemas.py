from pydantic import BaseModel, EmailStr, Field, field_validator
from .symbols import resolve
from datetime import datetime
from typing import Literal, Optional


class RegisterRequest(BaseModel):
    email: EmailStr
    password: str = Field(min_length=6)
    first_name: str = Field(min_length=1)
    last_name: str = Field(min_length=1)


class UserOut(BaseModel):
    email: EmailStr
    first_name: Optional[str] = None
    last_name: Optional[str] = None

    model_config = dict(from_attributes=True)


class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"


class SymbolInput(BaseModel):
    symbol: str = Field(min_length=1)

    @field_validator("symbol")
    @classmethod
    def valid_symbol(cls, value):
        return resolve(value)


class TransactionCreate(SymbolInput):
    side: Literal["BUY", "SELL"]
    qty: float = Field(gt=0)
    price: float = Field(gt=0)


class TransactionOut(BaseModel):
    id: int
    symbol: str
    side: str
    qty: float
    price: float
    created_at: datetime

    model_config = dict(from_attributes=True)


class PositionSummary(BaseModel):
    symbol: str
    qty: float
    avg_cost: float
    total_cost: float


class PortfolioSummaryResponse(BaseModel):
    positions: list[PositionSummary]


class AlarmCreate(SymbolInput):
    lower_bound: Optional[float] = None
    upper_bound: Optional[float] = None


class AlarmOut(BaseModel):
    id: int
    symbol: str
    lower_bound: Optional[float] = None
    upper_bound: Optional[float] = None
    is_triggered: bool
    created_at: datetime
    triggered_at: Optional[datetime] = None

    model_config = dict(from_attributes=True)


class Statement(BaseModel):
    id: int
    year: int
    quarter: int
    unit: str
    consolidated: bool
    published: str
    assets: float
    liabilities: float
    equity: float
    revenue: float | None = None
    profit: float | None = None
    equity_ratio: float | None = None
    liability_equity: float | None = None
    current_ratio: float | None = None
    cash_ratio: float | None = None
    net_margin: float | None = None
    gross_margin: float | None = None
    sales_growth: float | None = None
    profit_assets: float | None = None
    profit_change_assets: float | None = None
    asset_growth: float | None = None


class Disclosure(BaseModel):
    id: int
    tone: float
    title: str
    published: str


class KapSnapshot(BaseModel):
    report: Statement | None
    count_30d: int
    tone_30d: float | None
    applied: bool
    as_of: str
    data_through: str
    stale: bool
    releases: list[Disclosure]


class AnalysisSnapshot(BaseModel):
    kap: KapSnapshot | None = None
    as_of: str
    source: Literal["yahoo", "archive"]
    symbol: str
    horizon_days: int
    current_price: float
    change_percent: float | None
    news_status: str


class RankingResponse(AnalysisSnapshot):
    model_variant: Literal["v4"]
    model_mode: Literal["ranking"]
    trade_enabled: Literal[False]
    all_rank: int = Field(ge=1)
    all_count: int = Field(ge=1)
    liquid_rank: int | None = Field(ge=1)
    liquid_count: int = Field(ge=0)
    score_bps: float
    tier: str
    ret_5d_pct: float | None
    ret_60d_pct: float | None
    vol_60d_pct: float | None


class AnalyzeResponse(AnalysisSnapshot):
    calibrated: bool = False
    before_kap_up_probability: float | None = None
    model_variant: Literal["base", "v2"]
    missing_indicators: list[str] = Field(default_factory=list)
    model_mode: Literal["technical", "hybrid"]
    news_count: int
    sentiment_score: float | None
    technical_up_probability: float
    recommendation: str
    up_probability: float
    sell_probability: float = 0.0
    hold_probability: float = 0.0
    risk_score: float
    confidence: float
    reasons: list[str]
