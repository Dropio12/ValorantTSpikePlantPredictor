"""
Model loading and inference logic.
Loaded once at startup; all prediction calls go through predict().
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from schemas import PredictRequest

MODEL_PATH = Path(__file__).parent.parent / "ml" / "models" / "predictor.pkl"

_artifact = None


def load_model():
    global _artifact
    if _artifact is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. "
                "Run ml/collect.py → ml/features.py → ml/train.py first."
            )
        _artifact = joblib.load(MODEL_PATH)
    return _artifact


def _economy_type(t_loadout_total: int) -> str:
    if t_loadout_total < 10_000:
        return "eco"
    elif t_loadout_total < 20_000:
        return "force"
    return "full"


def _get_lag(rounds, lag: int, field: str, default):
    idx = len(rounds) - lag
    if idx < 0:
        return default
    val = getattr(rounds[idx], field)
    return val if val is not None else default


def _build_feature_vector(request, feature_cols: list, map_name: str) -> pd.DataFrame:
    rounds = request.rounds
    round_num = request.t_score + request.ct_score
    half = int(round_num >= 12)
    score_diff = request.t_score - request.ct_score
    economy_type = _economy_type(request.t_loadout_total)

    # Lag features
    last_site    = _get_lag(rounds, 1, "site", "NONE")
    last_outcome = _get_lag(rounds, 1, "outcome", "CT")
    last2_site   = _get_lag(rounds, 2, "site", "NONE")
    last2_outcome= _get_lag(rounds, 2, "outcome", "CT")
    last3_site   = _get_lag(rounds, 3, "site", "NONE")
    last3_outcome= _get_lag(rounds, 3, "outcome", "CT")
    last_had_plant = _get_lag(rounds, 1, "had_plant", False)
    first_kill_time_last = _get_lag(rounds, 1, "first_kill_time_ms", -1) or -1

    # Running site winrates from full history (not half-restricted — simple proxy)
    def site_winrate(site):
        wins = sum(1 for r in rounds if r.site == site and r.outcome == "T")
        visits = sum(1 for r in rounds if r.site == site)
        return wins / visits if visits > 0 else np.nan

    # Times gone per site in current half
    def times_gone(site):
        if half == 0:
            return sum(1 for i, r in enumerate(rounds) if r.site == site and (request.t_score + request.ct_score - len(rounds) + i) < 12)
        else:
            return sum(1 for i, r in enumerate(rounds) if r.site == site and (request.t_score + request.ct_score - len(rounds) + i) >= 12)

    row = {
        "map":              map_name,
        "round_num":        round_num,
        "half":             half,
        "score_diff":       score_diff,
        "economy_type":     economy_type,
        "last_site":        last_site,
        "last_outcome":     last_outcome,
        "last_2_site":      last2_site,
        "last_2_outcome":   last2_outcome,
        "last_3_site":      last3_site,
        "last_3_outcome":   last3_outcome,
        "site_A_winrate":   site_winrate("A"),
        "site_B_winrate":   site_winrate("B"),
        "site_C_winrate":   site_winrate("C"),
        "times_gone_A_half": times_gone("A"),
        "times_gone_B_half": times_gone("B"),
        "times_gone_C_half": times_gone("C"),
        "last_had_plant":   last_had_plant,
        "first_kill_time_last": first_kill_time_last,
    }

    df = pd.DataFrame([row])

    # Encode categoricals to match training dtype
    cat_cols = [
        "map", "economy_type",
        "last_site", "last_2_site", "last_3_site",
        "last_outcome", "last_2_outcome", "last_3_outcome",
    ]
    for col in cat_cols:
        df[col] = df[col].astype("category")

    return df[feature_cols]


def _apply_mask_and_normalize(probs: dict, valid_sites: list) -> dict:
    for site in ["A", "B", "C"]:
        if site not in valid_sites:
            probs[site] = 0.0
    total = sum(probs.values())
    if total > 0:
        probs = {k: v / total for k, v in probs.items()}
    return probs


def predict(request) -> dict:
    art = load_model()
    model = art["model"]
    le = art["label_encoder"]
    feature_cols = art["feature_cols"]
    site_mask = art["site_mask"]
    map_priors = art["map_priors"]

    map_name = request.map.lower()
    valid_sites = site_mask.get(map_name, ["A", "B", "C"])

    # Cold start: not enough history for lag features
    if len(request.rounds) < 3:
        priors = map_priors.get(map_name, {"A": 0.5, "B": 0.5, "C": 0.0})
        priors = _apply_mask_and_normalize(dict(priors), valid_sites)
        return {**priors, "valid_sites": valid_sites, "is_prior": True}

    X = _build_feature_vector(request, feature_cols, map_name)
    raw_probs = model.predict_proba(X)[0]
    classes = le.classes_

    probs = {cls: float(p) for cls, p in zip(classes, raw_probs)}
    # Fill any missing classes with 0
    for site in ["A", "B", "C"]:
        probs.setdefault(site, 0.0)

    probs = _apply_mask_and_normalize(probs, valid_sites)
    return {**probs, "valid_sites": valid_sites, "is_prior": False}
