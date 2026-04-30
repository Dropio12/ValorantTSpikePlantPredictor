"""
Phase 1: Data Collection
Fetches Valorant match data from Henrik's API.

Modes:
  radiant (default): Seeds from Radiant leaderboard (NA + EU).
                     Output: data/raw/matches/, data/processed/rounds.csv
  low-elo:           Seeds from data/seeds_low_elo.txt (one PUUID per line).
                     Output: data/raw/matches_low_elo/, data/processed/rounds_low_elo.csv

Run:
  python ml/collect.py                   # Radiant mode
  python ml/collect.py --mode low-elo    # Low-elo mode
"""

import os
import json
import asyncio
import csv
import argparse
from pathlib import Path
from collections import defaultdict

import httpx
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

BASE_URL = "https://api.henrikdev.xyz"
API_KEY = os.getenv("HENRIK_API_KEY", "")
DATA_DIR = Path(__file__).parent.parent / "data"
RAW_DIR = DATA_DIR / "raw" / "matches"
RAW_DIR_LOW_ELO = DATA_DIR / "raw" / "matches_low_elo"
PROCESSED_DIR = DATA_DIR / "processed"
SEEDS_LOW_ELO = DATA_DIR / "seeds_low_elo.txt"
REGIONS = ["na", "eu"]
RPM = 15  # conservative — free tier global limits hit hard

HEADERS = {"Authorization": API_KEY} if API_KEY else {}

# ---------------------------------------------------------------------------
# Tactical Feature Constants & Helpers
# ---------------------------------------------------------------------------

ULT_COSTS = {
    "Astra": 7, "Breach": 9, "Brimstone": 8, "Chamber": 8, "Clove": 7,
    "Cypher": 6, "Deadlock": 7, "Fade": 7, "Gekko": 7, "Harbor": 7,
    "Iso": 7, "Jett": 7, "KAY/O": 7, "Killjoy": 9, "Neon": 7,
    "Omen": 7, "Phoenix": 6, "Raze": 8, "Reyna": 6, "Sage": 8,
    "Skye": 7, "Sova": 8, "Viper": 8, "Vyse": 7, "Yoru": 7,
    # Codename mappings
    "Veto": 7, "Mage": 7, "Aggressio": 7, "Seeker": 7, "Cable": 7, "Byte": 7, "Cashew": 7, "Tejo": 7
}

AGENT_ROLES = {
    # Standard Names
    "Jett": "Duelist", "Phoenix": "Duelist", "Raze": "Duelist", "Reyna": "Duelist", "Yoru": "Duelist", "Neon": "Duelist", "Iso": "Duelist",
    "Sova": "Initiator", "Breach": "Initiator", "Skye": "Initiator", "KAY/O": "Initiator", "Fade": "Initiator", "Gekko": "Initiator",
    "Brimstone": "Controller", "Viper": "Controller", "Omen": "Controller", "Astra": "Controller", "Harbor": "Controller", "Clove": "Controller",
    "Killjoy": "Sentinel", "Cypher": "Sentinel", "Sage": "Sentinel", "Chamber": "Sentinel", "Deadlock": "Sentinel", "Vyse": "Sentinel",
    # Codename Names
    "Veto": "Initiator", "Mage": "Controller", "Aggressio": "Initiator", "Seeker": "Duelist", "Cable": "Sentinel", "Byte": "Controller", "Cashew": "Sentinel", "Tejo": "Initiator"
}

CENTROIDS_PATH = PROCESSED_DIR / "site_centroids.json"
CENTROIDS = {}
if CENTROIDS_PATH.exists():
    with open(CENTROIDS_PATH, "r") as f:
        CENTROIDS = json.load(f)

def get_site_from_coords(map_name, x, y, threshold=4000):
    """Map (x, y) to the nearest bomb site for the given map."""
    map_norm = map_name.capitalize()
    if map_norm not in CENTROIDS:
        return "MID/UNKNOWN"
    
    best_site = "MID"
    min_dist = threshold
    
    for site, coords in CENTROIDS[map_norm].items():
        dist = ((x - coords['x'])**2 + (y - coords['y'])**2)**0.5
        if dist < min_dist:
            min_dist = dist
            best_site = site
            
    return best_site


# ---------------------------------------------------------------------------
# Rate-limited HTTP client
# ---------------------------------------------------------------------------

class RateLimitedClient:
    def __init__(self, rpm: int = RPM):
        self._client = httpx.AsyncClient(headers=HEADERS, timeout=30)
        self._interval = 60.0 / rpm

    async def get(self, url: str, params: dict = None) -> dict | None:
        for attempt in range(4):
            try:
                resp = await self._client.get(url, params=params)
                if resp.status_code == 429:
                    retry_after = int(resp.headers.get("Retry-After", 30))
                    wait = max(retry_after, 30)  # always wait at least 30s on 429
                    print(f"\n  [rate limit] sleeping {wait}s")
                    await asyncio.sleep(wait)
                    continue
                if resp.status_code == 404:
                    print(f"\n  [404] {url}")
                    return None
                if resp.status_code != 200:
                    print(f"\n  [warn] {resp.status_code} for {url}")
                    return None
                await asyncio.sleep(self._interval)
                return resp.json()
            except httpx.RequestError as e:
                wait = 5 * (attempt + 1)
                print(f"\n  [error] {e} — retry in {wait}s")
                await asyncio.sleep(wait)
        return None

    async def close(self):
        await self._client.aclose()


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def load_seen_ids(raw_dir: Path) -> set:
    return {p.stem for p in raw_dir.glob("*.json")}


def save_match_json(raw_dir: Path, match_id: str, data: dict):
    path = raw_dir / f"{match_id}.json"
    path.write_text(json.dumps(data), encoding="utf-8")


# ---------------------------------------------------------------------------
# Step 1: Leaderboard seed
# ---------------------------------------------------------------------------

async def fetch_leaderboard(client: RateLimitedClient, region: str) -> list[str]:
    """Return list of PUUIDs from Radiant leaderboard."""
    url = f"{BASE_URL}/valorant/v1/leaderboard/{region}"
    data = await client.get(url, params={"api_key": API_KEY})
    if not data or "data" not in data:
        print(f"[warn] No leaderboard data for {region}")
        return []
    players = data["data"]
    puuids = [p["puuid"] for p in players if p.get("puuid")]
    print(f"[leaderboard] {region}: {len(puuids)} Radiant PUUIDs")
    return puuids


# ---------------------------------------------------------------------------
# Step 2: Match list per PUUID
# ---------------------------------------------------------------------------

async def fetch_match_list(client: RateLimitedClient, region: str, puuid: str, debug: bool = False) -> list[str]:
    """Return match IDs from a player's recent history."""
    url = f"{BASE_URL}/valorant/v3/by-puuid/matches/{region}/{puuid}"
    # Henrik v3 uses "filter" (not "mode") for queue type
    data = await client.get(url, params={"size": 50, "filter": "competitive"})
    if debug:
        print(f"\n  [debug] fetch_match_list({region}, {puuid[:8]}...)")
        if data is None:
            print("  [debug] response: None (request failed or non-200)")
        else:
            keys = list(data.keys()) if isinstance(data, dict) else type(data).__name__
            print(f"  [debug] response keys: {keys}, status: {data.get('status')}")
            if "data" not in (data or {}):
                print(f"  [debug] full response: {json.dumps(data)[:500]}")
            else:
                n = len(data["data"])
                print(f"  [debug] data length: {n}")
                if n == 0:
                    # Retry without filter to check if account has ANY matches at all
                    data2 = await client.get(url, params={"size": 5})
                    n2 = len(data2.get("data", [])) if data2 else 0
                    print(f"  [debug] retry without filter → {n2} matches")
                    if n2 == 0:
                        print("  [debug] Account has no matches in Henrik's cache. Try playing a game first.")
    if not data or "data" not in data:
        return []
    return [m["metadata"]["matchid"] for m in data["data"] if m and isinstance(m, dict) and m.get("metadata") and isinstance(m.get("metadata"), dict) and m["metadata"].get("matchid")]


# ---------------------------------------------------------------------------
# Step 3: Snowball — collect all PUUIDs from fetched matches
# ---------------------------------------------------------------------------

def extract_puuids_from_match(match_data: dict) -> list[str]:
    players = match_data.get("data", {}).get("players", {})
    all_players = players.get("all_players", [])
    return [p["puuid"] for p in all_players if p.get("puuid")]


def snowball_puuids(raw_dir: Path, min_appearances: int = 3) -> set[str]:
    """Return PUUIDs that appear in min_appearances+ already-fetched matches."""
    counter = defaultdict(int)
    for path in raw_dir.glob("*.json"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            for puuid in extract_puuids_from_match(data):
                counter[puuid] += 1
        except Exception:
            continue
    return {puuid for puuid, count in counter.items() if count >= min_appearances}


# ---------------------------------------------------------------------------
# Step 4: T-side color derivation
# ---------------------------------------------------------------------------

def derive_t_color(rounds: list) -> str | None:
    """
    Find which team color is the attacker (T-side) for the first half.
    Uses the team of the player who first planted a bomb in rounds 1-12.
    Falls back to kill_events if no plants found.
    """
    for rnd in rounds:
        rnd_num = rnd.get("round_num", rnd.get("id", 99))
        if rnd_num >= 12:
            break
        
        # V4 check
        pe_v4 = rnd.get("plant")
        if pe_v4 and pe_v4.get("site"):
            team = pe_v4.get("player", {}).get("team")
            if team in ("Red", "Blue"):
                return team
                
        # V3 check
        pe_v3 = rnd.get("plant_events")
        if pe_v3 and pe_v3.get("plant_site"):
            team = pe_v3.get("planted_by", {}).get("team")
            if team in ("Red", "Blue"):
                return team

    for rnd in rounds:
        rnd_num = rnd.get("round_num", rnd.get("id", 99))
        if rnd_num >= 12:
            break
        
        end_type = rnd.get("round_result", rnd.get("result", ""))
        
        if rnd.get("bomb_planted") and rnd.get("winning_team"):
            if "Defuse" not in end_type and "defuse" not in end_type:
                return rnd["winning_team"]
                
        # V4 representation
        if rnd.get("plant") and rnd.get("winning_team"):
            if "Defuse" not in end_type and "defuse" not in end_type:
                return rnd["winning_team"]

    return None


# ---------------------------------------------------------------------------
# Step 5: Parse rounds into CSV rows
# ---------------------------------------------------------------------------

def parse_match_to_rows(match_data: dict) -> list[dict]:
    """Convert a raw match JSON into a list of per-round dicts."""
    data = match_data.get("data", {})
    metadata = data.get("metadata", {})
    raw_map = metadata.get("map") or "unknown"
    if isinstance(raw_map, dict):
        map_name = str(raw_map.get("name", "unknown")).lower()
    else:
        map_name = str(raw_map).lower()
        
    match_id = metadata.get("matchid", metadata.get("match_id", ""))
    
    raw_mode = metadata.get("mode") or metadata.get("queue") or "unknown"
    if isinstance(raw_mode, dict):
        mode_str = str(raw_mode.get("id", raw_mode.get("name", "unknown"))).lower()
    else:
        mode_str = str(raw_mode).lower()

    if mode_str not in ("competitive", "ranked"):
        return []

    # Extract Agent Compositions
    players_data = data.get("players", [])
    if isinstance(players_data, dict):
        all_players = players_data.get("all_players", [])
    else:
        all_players = players_data

    team_agents = {"Red": [], "Blue": []}
    for p in all_players:
        team = (p.get("team_id") or p.get("team") or "").capitalize()
        agent_dict = p.get("agent")
        if isinstance(agent_dict, dict):
            agent_name = agent_dict.get("name")
        else:
            agent_name = p.get("character")
            
        if team in team_agents and agent_name:
            team_agents[team].append(agent_name)

    rounds = data.get("rounds", [])
    if not rounds:
        return []

    rounds = sorted(rounds, key=lambda r: r.get("round_num", r.get("id", 0)))

    t_color = derive_t_color(rounds)
    if t_color is None:
        # Can't determine sides — skip match
        return []

    ct_color = "Blue" if t_color == "Red" else "Red"
    kills_v4 = data.get("kills", [])

    rows = []
    t_score = 0
    ct_score = 0

    # Ult Tracking State: puuid -> points
    player_points = defaultdict(int)
    # puuid -> agent_name
    puuid_to_agent = {p.get("puuid"): p.get("character") or (p.get("agent") or {}).get("name") for p in all_players}
    for rnd in rounds:
        rnd_num = rnd.get("round_num")
        if rnd_num is None:
            rnd_num = rnd.get("id", -1)
        
        # Ensure rnd_num is an int for comparisons
        try:
            rnd_num = int(rnd_num)
        except (TypeError, ValueError):
            rnd_num = -1

        # Sides swap after round 12
        if rnd_num >= 12:
            effective_t = ct_color
            effective_ct = t_color
        else:
            effective_t = t_color
            effective_ct = ct_color

        # RESET ULTS at start of halves (Round 0 and Round 12)
        if rnd_num == 0 or rnd_num == 12:
            for pid in player_points:
                player_points[pid] = 0

        # Calculate Available Ults AT START OF ROUND
        t_ult_count = 0
        ct_ult_count = 0
        for p in all_players:
            pid = p.get("puuid")
            team_str = (p.get("team_id") or p.get("team") or "")
            team = team_str.capitalize()
            agent = puuid_to_agent.get(pid)
            cost = ULT_COSTS.get(agent, 7)
            if player_points[pid] >= cost:
                if team == effective_t:
                    t_ult_count += 1
                elif team == effective_ct:
                    ct_ult_count += 1

        winning_team = rnd.get("winning_team", "")
        round_winner = "T" if winning_team == effective_t else "CT"

        # Plant info
        pe_v4 = rnd.get("plant")
        pe_v3 = rnd.get("plant_events")
        if pe_v4 and pe_v4.get("site"):
            plant_site = pe_v4.get("site")
            plant_time_ms = pe_v4.get("round_time_in_ms")
        elif pe_v3 and pe_v3.get("plant_site"):
            plant_site = pe_v3.get("plant_site")
            plant_time_ms = pe_v3.get("plant_time_in_round")
        else:
            plant_site = "NONE"
            plant_time_ms = None

        # Economy & Ult tracking setup
        player_stats = rnd.get("player_stats", rnd.get("stats", []))
        t_loadout_total = 0
        ct_loadout_total = 0
        used_ult = set()

        for ps in player_stats:
            player_obj = ps.get("player")
            pid = ps.get("player_puuid")
            if not pid and isinstance(player_obj, dict):
                pid = player_obj.get("puuid")
            
            team_str = ""
            if isinstance(player_obj, dict) and "team" in player_obj:
                team_str = player_obj["team"]
            elif "player_team" in ps:
                team_str = ps["player_team"]
            elif "team" in ps:
                team_str = ps["team"]
            
            team = (team_str or "").capitalize()
            econ = ps.get("economy") or {}
            loadout_val = econ.get("loadout_value", 0)

            if team == effective_t:
                t_loadout_total += loadout_val
            elif team == effective_ct:
                ct_loadout_total += loadout_val

            # Check if ultimate was used this round
            casts = ps.get("ability_casts") or {}
            # Handle null values in JSON (casts.get("ultimate") could be None)
            ult_cast_count = casts.get("ultimate") or 0
            if ult_cast_count > 0:
                used_ult.add(pid)

        # First kill in the round + Site Resolution
        first_kill_time_ms = None
        first_kill_victim_team = None
        first_kill_site = "UNKNOWN"
        
        kill_events = rnd.get("kill_events", [])
        if kill_events:
            kill_events_sorted = sorted(kill_events, key=lambda k: k.get("kill_time_in_round") or 999999)
            fk = kill_events_sorted[0]
            first_kill_time_ms = fk.get("kill_time_in_round")
            victim_team = (fk.get("victim_team") or "").capitalize()
            first_kill_victim_team = "T" if victim_team == effective_t else "CT"
            
            # Map location
            loc = fk.get("location") or {}
            fk_x = loc.get("x")
            fk_y = loc.get("y")
            if fk_x is not None and fk_y is not None:
                first_kill_site = get_site_from_coords(map_name, fk_x, fk_y)
                
        elif kills_v4:
            round_kills = [k for k in kills_v4 if k.get("round") == rnd_num]
            if round_kills:
                round_kills_sorted = sorted(round_kills, key=lambda k: k.get("time_in_round_in_ms") or 999999)
                fk = round_kills_sorted[0]
                first_kill_time_ms = fk.get("time_in_round_in_ms")
                victim_team = (fk.get("victim", {}).get("team") or "").capitalize()
                first_kill_victim_team = "T" if victim_team == effective_t else "CT"
                
                # Map location
                loc = fk.get("location") or {}
                fk_x = loc.get("x")
                fk_y = loc.get("y")
                if fk_x is not None and fk_y is not None:
                    first_kill_site = get_site_from_coords(map_name, fk_x, fk_y)


        # Update Ult Points for next round
        # Kills in this round
        round_kills_data = [k for k in kills_v4 if k.get("round") == rnd_num] if kills_v4 else rnd.get("kill_events", [])
        for k in round_kills_data:
            # Killer gets 1
            killer_val = k.get("killer") or k.get("killer_puuid") or k.get("player_puuid")
            killer_pid = killer_val.get("puuid") if isinstance(killer_val, dict) else killer_val
            if killer_pid: player_points[killer_pid] += 1
            
            # Victim gets 1
            victim_val = k.get("victim")
            victim_pid = victim_val.get("puuid") if isinstance(victim_val, dict) else victim_val
            if victim_pid: player_points[victim_pid] += 1

        # Plant points
        if pe_v4 and pe_v4.get("planter"):
            player_points[pe_v4["planter"]] += 1

        # Defuse points
        de_v4 = rnd.get("defuse")
        if de_v4 and de_v4.get("defuser"):
            player_points[de_v4["defuser"]] += 1

        # Consume Points
        for pid in used_ult:
            agent = puuid_to_agent.get(pid)
            cost = ULT_COSTS.get(agent, 7)
            player_points[pid] = max(0, player_points[pid] - cost)

        # Skip malformed rounds
        if t_loadout_total == 0 and rnd_num > 0:
            if round_winner == "T": t_score += 1
            else: ct_score += 1
            continue

        # Role Counts
        atk_agents = team_agents.get(effective_t, [])
        def_agents = team_agents.get(effective_ct, [])
        
        def count_roles(agents):
            counts = {"Duelist": 0, "Initiator": 0, "Controller": 0, "Sentinel": 0}
            for a in agents:
                role = AGENT_ROLES.get(a)
                if role in counts:
                    counts[role] += 1
            return counts

        atk_roles = count_roles(atk_agents)
        def_roles = count_roles(def_agents)

        rows.append({
            "match_id": match_id,
            "map": map_name,
            "round_num": rnd_num,
            "t_color": effective_t,
            "round_winner": round_winner,
            "plant_site": plant_site,
            "plant_time_ms": plant_time_ms,
            "t_loadout_total": t_loadout_total,
            "ct_loadout_total": ct_loadout_total,
            "econ_delta": t_loadout_total - ct_loadout_total,
            "t_ult_count": t_ult_count,
            "ct_ult_count": ct_ult_count,
            "first_kill_time_ms": first_kill_time_ms,
            "first_kill_victim_team": first_kill_victim_team,
            "first_kill_site": first_kill_site,
            "t_score_start": t_score,
            "ct_score_start": ct_score,
            "atk_duelist": atk_roles["Duelist"],
            "atk_initiator": atk_roles["Initiator"],
            "atk_controller": atk_roles["Controller"],
            "atk_sentinel": atk_roles["Sentinel"],
            "def_duelist": def_roles["Duelist"],
            "def_initiator": def_roles["Initiator"],
            "def_controller": def_roles["Controller"],
            "def_sentinel": def_roles["Sentinel"],
            "atk_comp": ";".join(sorted(atk_agents)),
            "def_comp": ";".join(sorted(def_agents)),
        })

        if round_winner == "T":
            t_score += 1
        else:
            ct_score += 1


    return rows


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

async def main():
    parser = argparse.ArgumentParser(description="Collect Valorant match data")
    parser.add_argument(
        "--mode",
        choices=["radiant", "low-elo"],
        default="radiant",
        help="radiant: seed from leaderboard (default). low-elo: seed from seeds_low_elo.txt",
    )
    parser.add_argument(
        "--parse-only",
        action="store_true",
        help="Skip API collection and just re-parse existing JSONs to CSV",
    )
    args = parser.parse_args()
    low_elo = args.mode == "low-elo"
    parse_only = args.parse_only

    # Mode-specific paths
    raw_dir = RAW_DIR_LOW_ELO if low_elo else RAW_DIR
    csv_filename = "rounds_low_elo.csv" if low_elo else "rounds.csv"
    match_ids_filename = "match_ids_low_elo.json" if low_elo else "match_ids.json"
    snowball_filename = "snowball_match_ids_low_elo.json" if low_elo else "snowball_match_ids.json"
    snowball_min = 2 if low_elo else 3  # fewer seed matches in low-elo mode

    raw_dir.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    seen_match_ids = load_seen_ids(raw_dir)

    if not parse_only:
        if not API_KEY:
            print("[error] No HENRIK_API_KEY found. Copy ml/.env.example to ml/.env and add your key.")
            return

        print(f"[mode] {'low-elo' if low_elo else 'radiant'}")
        client = RateLimitedClient()

        # --- Step 1: Seed PUUIDs ---
        seed_puuids: dict[str, str] = {}  # puuid -> region

        if low_elo:
            if not SEEDS_LOW_ELO.exists():
                print(f"[error] Seeds file not found: {SEEDS_LOW_ELO}")
                return
            lines = SEEDS_LOW_ELO.read_text(encoding="utf-8").splitlines()
            resolved_lines = []
            changed = False
            for line in lines:
                entry = line.strip()
                if not entry:
                    continue
                if "#" in entry:
                    # name#tag format — resolve to PUUID via Henrik's API
                    name, tag = entry.split("#", 1)
                    print(f"[seed] Resolving {entry} → PUUID...")
                    url = f"{BASE_URL}/valorant/v1/account/{name}/{tag}"
                    acct = await client.get(url)
                    if not acct or "data" not in acct:
                        print(f"[error] Could not resolve {entry}. Check your Riot ID spelling.")
                        return
                    puuid = acct["data"].get("puuid")
                    region_hint = acct["data"].get("region", "na").lower()
                    if not puuid:
                        print(f"[error] No PUUID in response for {entry}: {acct}")
                        return
                    print(f"[seed] {entry} → {puuid} (region: {region_hint})")
                    seed_puuids[puuid] = region_hint
                    resolved_lines.append(puuid)
                    changed = True
                else:
                    # Already a raw PUUID
                    resolved_lines.append(entry)
                    seed_puuids[entry] = "na"
            if changed:
                # Rewrite seeds file with resolved PUUIDs so we don't re-hit the API next time
                SEEDS_LOW_ELO.write_text("\n".join(resolved_lines) + "\n", encoding="utf-8")
                print(f"[seed] Updated {SEEDS_LOW_ELO.name} with resolved PUUIDs")
            print(f"[seed] Loaded {len(seed_puuids)} PUUIDs from {SEEDS_LOW_ELO.name}")
        else:
            for region in REGIONS:
                puuids = await fetch_leaderboard(client, region)
                for p in puuids[:200]:  # 200 per region = 400 seeds
                    seed_puuids[p] = region
            print(f"\n[seed] Total seed PUUIDs: {len(seed_puuids)}")

        # --- Step 2: Collect match IDs from seed players ---
        match_ids_cache = PROCESSED_DIR / match_ids_filename

        all_match_ids: dict[str, str] = {}
        if match_ids_cache.exists():
            all_match_ids = json.loads(match_ids_cache.read_text(encoding="utf-8"))
            print(f"\n[phase 2] Loaded {len(all_match_ids)} match IDs from cache.")

        if len(all_match_ids) < len(seed_puuids) * 10:
            print("\n[phase 2] Fetching match lists from seed players...")
            for puuid, region in tqdm(seed_puuids.items(), desc="Match lists"):
                ids = await fetch_match_list(client, region, puuid, debug=low_elo)
                if not ids and low_elo:
                    # try the other region as fallback for low-elo seeds
                    other = "eu" if region == "na" else "na"
                    ids = await fetch_match_list(client, other, puuid, debug=low_elo)
                    if ids:
                        seed_puuids[puuid] = other  # update region for later use
                for mid in ids:
                    if mid not in seen_match_ids:
                        all_match_ids[mid] = seed_puuids[puuid]
                match_ids_cache.write_text(json.dumps(all_match_ids), encoding="utf-8")
            print(f"[phase 2] {len(all_match_ids)} match IDs ready.")
        else:
            print(f"\n[phase 2] Cache is well-populated. Skipping re-fetch of seed players.")
            all_match_ids = {k: v for k, v in all_match_ids.items() if k not in seen_match_ids}

        # --- Step 3: Fetch match details ---
        print("\n[phase 3] Fetching match details...")
        for match_id, region in tqdm(all_match_ids.items(), desc="Match details"):
            if match_id in seen_match_ids:
                continue
            url = f"{BASE_URL}/valorant/v4/match/{region}/{match_id}"
            data = await client.get(url)
            if data:
                save_match_json(raw_dir, match_id, data)
                seen_match_ids.add(match_id)

        # --- Step 3b: Snowball ---
        print(f"\n[snowball] Scanning collected matches for recurring PUUIDs (min={snowball_min})...")
        snowball = snowball_puuids(raw_dir, min_appearances=snowball_min)
        print(f"[snowball] {len(snowball)} PUUIDs found")

        new_puuids = snowball - set(seed_puuids.keys())
        print(f"[snowball] Fetching match lists for {len(new_puuids)} new PUUIDs...")

        snowball_match_ids: dict[str, str] = {}
        snowball_cache = PROCESSED_DIR / snowball_filename

        if snowball_cache.exists():
            snowball_match_ids = json.loads(snowball_cache.read_text(encoding="utf-8"))
            print(f"[snowball] Loaded {len(snowball_match_ids)} snowball match IDs from cache.")

        for puuid in tqdm(list(new_puuids)[:2000], desc="Snowball match lists"):
            ids = await fetch_match_list(client, "na", puuid)
            if not ids:
                ids = await fetch_match_list(client, "eu", puuid)
            for mid in ids:
                if mid not in seen_match_ids:
                    snowball_match_ids[mid] = "na"
            snowball_cache.write_text(json.dumps(snowball_match_ids), encoding="utf-8")

        print(f"[snowball] {len(snowball_match_ids)} total snowball match IDs to fetch")

        for match_id, region in tqdm(snowball_match_ids.items(), desc="Snowball details"):
            if match_id in seen_match_ids:
                continue
            url = f"{BASE_URL}/valorant/v4/match/{region}/{match_id}"
            data = await client.get(url)
            if data:
                save_match_json(raw_dir, match_id, data)
                seen_match_ids.add(match_id)
        
        await client.close()
    else:
        print(f"[parse-only] Skipping collection. Parsing existing JSONs from {raw_dir}...")

    # --- Step 4: Parse all raw matches to CSV ---
    csv_path = PROCESSED_DIR / csv_filename
    print(f"\n[phase 4] Parsing all matches to {csv_path.name}...")
    fieldnames = [
        "match_id", "map", "round_num", "t_color", "round_winner",
        "plant_site", "plant_time_ms", "t_loadout_total", "ct_loadout_total",
        "econ_delta", "t_ult_count", "ct_ult_count",
        "first_kill_time_ms", "first_kill_victim_team", "first_kill_site",
        "t_score_start", "ct_score_start",
        "atk_duelist", "atk_initiator", "atk_controller", "atk_sentinel",
        "def_duelist", "def_initiator", "def_controller", "def_sentinel",
        "atk_comp", "def_comp",
    ]

    total_rows = 0
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for path in tqdm(list(raw_dir.glob("*.json")), desc="Parsing"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                rows = parse_match_to_rows(data)
                writer.writerows(rows)
                total_rows += len(rows)
            except Exception as e:
                print(f"\n  [parse error] {path.name}: {e}")


    print(f"\n[done] {total_rows} rounds written to {csv_path}")
    print(f"       {len(seen_match_ids)} total matches collected")


if __name__ == "__main__":
    asyncio.run(main())
