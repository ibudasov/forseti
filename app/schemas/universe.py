from __future__ import annotations

from typing import Optional

from pydantic import BaseModel, Field

from app.db.models import SectorTag


class UniverseItem(BaseModel):
    ticker: str
    name: Optional[str] = None
    exchange: Optional[str] = None
    sector_tag: SectorTag


class UniverseResponse(BaseModel):
    universe_size: int = Field(ge=0)
    items: list[UniverseItem] = Field(default_factory=list)
