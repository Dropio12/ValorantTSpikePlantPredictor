"""
Model loading and inference logic for per-map models.
"""

import numpy as np
import pandas as pd
import joblib
from pathlib import Path

MODEL_PATH = Path(__file__).parent.parent / "ml" / "models" / "predictor.pkl"

_artifact = None
AGENT_ROLES = {
    "Jett": "Duelist", "Phoenix": "Duelist", "Neon": "Duelist", "Raze": "Duelist", "Yoru": "Duelist", "Reyna": "Duelist", "Iso": "Duelist",
    "Sova": "Initiator", "Breach": "Initiator", "Skye": "Initiator", "KAY/O": "Initiator", "Fade": "Initiator", "Gekko": "Initiator",
    "Viper": "Controller", "Brimstone": "Controller", "Omen": "Controller", "Astra": "Controller", "Harbor": "Controller", "Clove": "Controller",
    "Killjoy": "Sentinel", "Cypher": "Sentinel", "Sage": "Sentinel", "Chamber": "Sentinel", "Deadlock": "Sentinel", "Vyse": "Sentinel",
    # internal codenames
    "Veto": "Initiator", # Fade
    "AggroBot": "Initiator", # Gekko
    "Wraith": "Controller", # Omen
}


def load_model():
    global _artifact
    if _artifact is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Model not found at {MODEL_PATH}. "
                "Run ml/features.py then ml/train.py first."
            )
        _artifact = joblib.load(MODEL_PATH)
    return _artifact


def _classify_economy(loadout_total: int) -> int:
    """Standardized economy classification: Eco (0), Force (1), Full (2)."""
    avg = loadout_total / 5.0
    if avg < 2100: return 0
    if avg < 3900: return 1
    return 2


def _get_lag(rounds, lag: int, field: str, default):
    idx = len(rounds) - lag
    if idx < 0:
        return default
    val = getattr(rounds[idx], field)
    return val if val is not None else default


def _last_planted(rounds, field: str, default):
    """Scan back up to 5 rounds for the last round where T actually planted."""
    for lag in range(1, 6):
        idx = len(rounds) - lag
        if idx < 0:
            break
        r = rounds[idx]
        if r.site != "NONE":
            return getattr(r, field)
    return default


def _rounds_since_site(rounds, site: str) -> int:
    for lag in range(1, 6):
        idx = len(rounds) - lag
        if idx < 0:
            break
        if rounds[idx].site == site:
            return lag
    return 6


def _rounds_since_any_plant(rounds) -> int:
    for lag in range(1, 6):
        idx = len(rounds) - lag
        if idx < 0:
            break
        if rounds[idx].site != "NONE":
            return lag
    return 6


def _site_streak(rounds) -> int:
    if not rounds or rounds[-1].site == "NONE":
        return 0
    last = rounds[-1].site
    streak = 1
    for i in range(len(rounds) - 2, max(len(rounds) - 6, -1), -1):
        if rounds[i].site == last:
            streak += 1
        else:
            break
    return streak


def _build_feature_vector(request, feat_cols: list, map_name: str, meta_mappings: dict) -> pd.DataFrame:
    rounds = request.rounds
    round_num = request.t_score + request.ct_score
    half = int(round_num >= 12)
    score_diff = request.t_score - request.ct_score
    
    t_loadout = request.t_loadout_total
    ct_loadout = getattr(request, "ct_loadout_total", 0) or (request.ct_score * 3000) # Fallback

    last_planted_site = _last_planted(rounds, "site", "NONE")
    last_planted_outcome = _last_planted(rounds, "outcome", "CT")

    # Count times gone per site in current half
    def times_gone(site):
        count = 0
        for i, r in enumerate(rounds):
            rn = round_num - len(rounds) + i
            in_current_half = (rn >= 12) == (half == 1)
            if in_current_half and r.site == site:
                count += 1
        return count

    # Site winrate from history
    def site_winrate(site):
        wins = sum(1 for r in rounds if r.site == site and r.outcome == "T")
        visits = sum(1 for r in rounds if r.site == site)
        return wins / visits if visits > 0 else np.nan

    row = {
        "round_num":             round_num,
        "half":                  half,
        "score_diff":            score_diff,
        "att_buy_type":          _classify_economy(t_loadout),
        "def_buy_type":          _classify_economy(ct_loadout),
        "credit_diff":           t_loadout - ct_loadout,
        "last_site":             _get_lag(rounds, 1, "site", "NONE"),
        "last_outcome":          _get_lag(rounds, 1, "outcome", "CT"),
        "last_2_site":           _get_lag(rounds, 2, "site", "NONE"),
        "last_2_outcome":        _get_lag(rounds, 2, "outcome", "CT"),
        "last_3_site":           _get_lag(rounds, 3, "site", "NONE"),
        "last_3_outcome":        _get_lag(rounds, 3, "outcome", "CT"),
        "last_4_site":           _get_lag(rounds, 4, "site", "NONE"),
        "last_4_outcome":        _get_lag(rounds, 4, "outcome", "CT"),
        "last_5_site":           _get_lag(rounds, 5, "site", "NONE"),
        "last_5_outcome":        _get_lag(rounds, 5, "outcome", "CT"),
        "site_A_winrate":        site_winrate("A"),
        "site_B_winrate":        site_winrate("B"),
        "site_C_winrate":        site_winrate("C"),
        "times_gone_A_half":     times_gone("A"),
        "times_gone_B_half":     times_gone("B"),
        "times_gone_C_half":     times_gone("C"),
        "last_planted_site":     last_planted_site,
        "last_planted_outcome":  last_planted_outcome,
        "rounds_since_plant":    _rounds_since_any_plant(rounds),
        "rounds_since_A":        _rounds_since_site(rounds, "A"),
        "rounds_since_B":        _rounds_since_site(rounds, "B"),
        "rounds_since_C":        _rounds_since_site(rounds, "C"),
        "site_streak":           _site_streak(rounds),
        "is_repeat_site":        int(last_planted_site == _get_lag(rounds, 1, "site", "NONE")),
        "last_had_plant":        _get_lag(rounds, 1, "had_plant", False),
        "first_kill_time_last":  _get_lag(rounds, 1, "first_kill_time_ms", -1) or -1,
        # tactical features
        "t_ult_count":           getattr(request, "t_ult_count", 0),
        "ct_ult_count":          getattr(request, "ct_ult_count", 0),
        "first_kill_site":       getattr(request, "first_kill_site", "NONE"),
        "econ_delta":            t_loadout - ct_loadout,
        "t_loadout_total":       t_loadout,
        "ct_loadout_total":      ct_loadout,
    }

    # Add role counts
    atk_players = getattr(request, "atk_players", [])  # Expecting list of agent names
    def_players = getattr(request, "def_players", [])
    
    for side, players in [("atk", atk_players), ("def", def_players)]:
        counts = {"Duelist": 0, "Initiator": 0, "Controller": 0, "Sentinel": 0}
        for a in players:
            role = AGENT_ROLES.get(a)
            if role in counts:
                counts[role] += 1
        for role, count in counts.items():
            row[f"{side}_{role.lower()}"] = count

    df = pd.DataFrame([row])
    cat_cols = [
        "economy_type",
        "last_site", "last_2_site", "last_3_site", "last_4_site", "last_5_site",
        "last_outcome", "last_2_outcome", "last_3_outcome", "last_4_outcome", "last_5_outcome",
        "last_planted_site", "last_planted_outcome",
        "first_kill_site",
    ]
    for col in cat_cols:
        if col in df.columns:
            df[col] = df[col].astype("category")

    # Hardware Awareness: Ensure all features expected by the model exist (zero-pad missing agent features)
    for col in feat_cols:
        if col not in df.columns:
            df[col] = 0.0

    # Robust Feature Alignment: Map the model's expectation to the request data
    for col in feat_cols:
        if col not in df.columns:
            # Smart Default: Sites/Outcomes get "NONE", numbers get 0
            if any(x in col for x in ["site", "outcome", "type", "comp"]):
                df[col] = "NONE"
            else:
                df[col] = 0.0
        
        # Manual Label Encoding (Ensures no strings reach the model)
        col_mapping = meta_mappings.get(col)
        if col_mapping:
            # Map the string value to its integer ID
            val = str(df[col].iloc[0])
            df[col] = col_mapping.get(val, col_mapping.get("NONE", 0))
            df[col] = df[col].astype("int32")
        else:
            # Numeric conversion
            df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0).astype("float32")

    return df[feat_cols]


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
    per_map = art["per_map_models"]
    site_mask = art["site_mask"]
    map_priors = art.get("map_priors", {})
    mappings = art.get("mappings", {})

    map_name = request.map.lower()
    valid_sites = site_mask.get(map_name, ["A", "B", "C"])

    # Cold start: not enough history
    if len(request.rounds) < 3:
        priors = dict(map_priors.get(map_name, {"A": 0.5, "B": 0.5, "C": 0.0}))
        priors = _apply_mask_and_normalize(priors, valid_sites)
        return {**priors, "valid_sites": valid_sites, "is_prior": True}

    if map_name not in per_map:
        # Map not in training data — fall back to priors
        priors = dict(map_priors.get(map_name, {"A": 0.5, "B": 0.5, "C": 0.0}))
        priors = _apply_mask_and_normalize(priors, valid_sites)
        return {**priors, "valid_sites": valid_sites, "is_prior": True}

    map_art = per_map[map_name]
    model = map_art["model"]
    feat_cols = map_art["feature_cols"]
    
    # Use global mapping if label_encoder is missing (MapExpert style)
    if map_art.get("label_encoder") is not None:
        classes = map_art["label_encoder"].classes_
    else:
        site_mapping = mappings.get("next_site", {"A": 0, "B": 1, "C": 2})
        classes = sorted(site_mapping.keys(), key=lambda x: site_mapping[x])

    X = _build_feature_vector(request, feat_cols, map_name, mappings)
    raw_probs = model.predict_proba(X)[0]

    probs = {cls: float(p) for cls, p in zip(classes, raw_probs)}
    for site in ["A", "B", "C"]:
        probs.setdefault(site, 0.0)

    probs = _apply_mask_and_normalize(probs, valid_sites)
    return {**probs, "valid_sites": valid_sites, "is_prior": False}
