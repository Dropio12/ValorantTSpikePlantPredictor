from typing import List, Literal, Optional
from pydantic import BaseModel


class RoundRecord(BaseModel):
    site: Literal["A", "B", "C", "NONE"]
    outcome: Literal["T", "CT"]
    had_plant: bool
    first_kill_time_ms: Optional[float] = None
    first_kill_site: Optional[Literal["A", "B", "C", "MID", "NONE"]] = "NONE"
    t_ult_count: int = 0
    ct_ult_count: int = 0


class PredictRequest(BaseModel):
    map: str
    rounds: List[RoundRecord]   # ordered oldest-first, most recent last
    t_score: int
    ct_score: int
    t_loadout_total: int        # sum of 5 T-side players' loadout values this round
    t_ult_count: int = 0        # Current round ultimates
    ct_ult_count: int = 0
    first_kill_site: Optional[Literal["A", "B", "C", "MID", "NONE"]] = "NONE"


class PredictResponse(BaseModel):
    A: float
    B: float
    C: float
    valid_sites: List[str]
    is_prior: bool              # True if returning prior (not enough round history yet)
