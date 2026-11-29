"""Auto-trader settings: what a user controls on an AI-run portfolio."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

AssetClass = Literal["stocks", "crypto"]
RiskLevel = Literal["conservative", "moderate", "aggressive"]

# Annual portfolio volatility targets. Crypto is far more volatile than
# stocks, so its targets are higher, otherwise it would barely be invested.
VOL_TARGET: dict[str, dict[str, float]] = {
    "stocks": {"conservative": 0.10, "moderate": 0.15, "aggressive": 0.22},
    "crypto": {"conservative": 0.25, "moderate": 0.40, "aggressive": 0.60},
}


class AutoTraderSettings(BaseModel):
    allocation: float = Field(gt=0, description="dollars the auto-trader may invest")
    risk_level: RiskLevel = "moderate"
    max_positions: int = Field(15, ge=1, le=50)
    max_position_pct: float = Field(0.15, gt=0, le=1.0, description="max weight of one holding")
    exclude: list[str] = Field(default_factory=list, description="symbols never to buy")
    rebalance_days: int = Field(5, ge=1, le=30)

    @field_validator("exclude")
    @classmethod
    def _norm(cls, v: list[str]) -> list[str]:
        from ..ingestion.types import normalize_symbol

        return sorted({normalize_symbol(s) for s in v if s.strip()})
