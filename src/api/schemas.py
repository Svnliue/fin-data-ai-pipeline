from datetime import date

from pydantic import BaseModel, Field


class WatchlistAddRequest(BaseModel):
    symbol: str = Field(min_length=1, max_length=10, examples=["NFLX"])
    asset_type: str | None = Field(default=None, examples=["STOCK"])


class WatchlistTypeRequest(BaseModel):
    asset_type: str = Field(examples=["LEVERAGED"])


class BuyRequest(BaseModel):
    shares: float = Field(gt=0, examples=[5])
    entry_price: float = Field(gt=0, examples=[150.0])
    entry_date: date | None = None


class SellRequest(BaseModel):
    shares: float | None = Field(default=None, gt=0, description="Boş bırakılırsa tamamı satılır")
    exit_price: float | None = Field(default=None, gt=0, description="Boş bırakılırsa son kapanış kullanılır")


class RagRequest(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    symbol: str | None = Field(default=None, max_length=10)
    top_k: int = Field(default=3, ge=1, le=10)


class PipelineRunRequest(BaseModel):
    skip_fetch: bool = False
    notify: bool = False
