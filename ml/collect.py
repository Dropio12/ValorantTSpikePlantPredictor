"""
Phase 1: Data Collection
Fetches high-elo Valorant match data from Henrik's API.

Steps:
  1. Seed from Radiant leaderboard (NA + EU)
  2. Collect match lists per PUUID
  3. Snowball: extract all PUUIDs seen in matches, keep those appearing 3+ times
  4. Fetch full match detail for all unique match IDs
  5. Parse rounds into rows and save to data/processed/rounds.csv

Run: python ml/collect.py
"""

import os
import json
import asyncio
import csv
from pathlib import Path
from collections import defaultdict

import httpx
from tqdm import tqdm
from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

BASE_URL = "https://api.henrikdev.xyz"
API_KEY = os.getenv("HENRIK_API_KEY", "")
RAW_DIR = Path(__file__).parent.parent / "data" / "raw" / "matches"
PROCESSED_DIR = Path(__file__).parent.parent / "data" / "processed"
REGIONS = ["na", "eu"]
RPM = 15  # conservative — free tier global limits hit hard

HEADERS = {"Authorization": API_KEY} if API_KEY else {}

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

async def fetch_match_list(client: RateLimitedClient, region: str, puuid: str) -> list[str]:
    """Return match IDs from a player's recent history."""
    url = f"{BASE_URL}/valorant/v3/by-puuid/matches/{region}/{puuid}"
    data = await client.get(url, params={"size": 50, "mode": "competitive"})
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

    for rnd in rounds:
        rnd_num = rnd.get("round_num", rnd.get("id", -1))

        # Sides swap after round 12 (0-indexed: rounds 0-11 first half, 12-23 second)
        if rnd_num >= 12:
            effective_t = ct_color
            effective_ct = t_color
        else:
            effective_t = t_color
            effective_ct = ct_color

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

        # Economy: sum T-side player loadout values
        player_stats = rnd.get("player_stats", rnd.get("stats", []))
        t_loadout_total = 0
        for ps in player_stats:
            team_str = ""
            if "player" in ps and "team" in ps["player"]:
                team_str = ps["player"]["team"]
            elif "player_team" in ps:
                team_str = ps["player_team"]
            elif "team" in ps:
                team_str = ps["team"]
            
            team = (team_str or "").capitalize()
            if team == effective_t:
                econ = ps.get("economy") or {}
                t_loadout_total += econ.get("loadout_value", 0)

        # First kill in the round
        first_kill_time_ms = None
        first_kill_victim_team = None
        
        kill_events = rnd.get("kill_events", [])
        if kill_events:
            kill_events_sorted = sorted(kill_events, key=lambda k: k.get("kill_time_in_round", 999999))
            fk = kill_events_sorted[0]
            first_kill_time_ms = fk.get("kill_time_in_round")
            victim_team = (fk.get("victim_team") or "").capitalize()
            first_kill_victim_team = "T" if victim_team == effective_t else "CT"
        elif kills_v4:
            round_kills = [k for k in kills_v4 if k.get("round") == rnd_num]
            if round_kills:
                round_kills_sorted = sorted(round_kills, key=lambda k: k.get("time_in_round_in_ms", 999999))
                fk = round_kills_sorted[0]
                first_kill_time_ms = fk.get("time_in_round_in_ms")
                victim_team = (fk.get("victim", {}).get("team") or "").capitalize()
                first_kill_victim_team = "T" if victim_team == effective_t else "CT"

        # Skip malformed rounds (surrender artifact: zero economy on full buy maps)
        if t_loadout_total == 0 and rnd_num > 0:
            # Update score and continue
            if round_winner == "T":
                t_score += 1
            else:
                ct_score += 1
            continue

        rows.append({
            "match_id": match_id,
            "map": map_name,
            "round_num": rnd_num,
            "t_color": effective_t,
            "round_winner": round_winner,
            "plant_site": plant_site,
            "plant_time_ms": plant_time_ms,
            "t_loadout_total": t_loadout_total,
            "first_kill_time_ms": first_kill_time_ms,
            "first_kill_victim_team": first_kill_victim_team,
            "t_score_start": t_score,
            "ct_score_start": ct_score,
            "atk_comp": ",".join(sorted(team_agents.get(effective_t, []))),
            "def_comp": ",".join(sorted(team_agents.get(effective_ct, []))),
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
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    if not API_KEY:
        print("[error] No HENRIK_API_KEY found. Copy ml/.env.example to ml/.env and add your key.")
        return

    client = RateLimitedClient()

    # --- Step 1: Leaderboard seed ---
    seed_puuids: dict[str, str] = {}  # puuid -> region
    for region in REGIONS:
        puuids = await fetch_leaderboard(client, region)
        for p in puuids[:200]:  # 200 per region = 400 seeds, huge snowball net
            seed_puuids[p] = region

    print(f"\n[seed] Total seed PUUIDs: {len(seed_puuids)}")

    # --- Step 2: Collect match IDs from seed players ---
    seen_match_ids = load_seen_ids(RAW_DIR)
    match_ids_cache = PROCESSED_DIR / "match_ids.json"
    
    all_match_ids: dict[str, str] = {}
    if match_ids_cache.exists():
        all_match_ids = json.loads(match_ids_cache.read_text(encoding="utf-8"))
        print(f"\n[phase 2] Loaded {len(all_match_ids)} match IDs from cache.")

    # Only fetch if we clearly haven't fetched all 400 yet, or if cache is small
    # (Checking if all 400 were done is tricky without a separate file, so we just run the fetch loop 
    # but since it returns overlapping IDs, it will only append NEW ones to the dictionary).
    # To truly avoid repetitive fetches, we skip if we already have a healthy cache:
    if len(all_match_ids) < len(seed_puuids) * 10:
        print("\n[phase 2] Fetching match lists from seed players...")
        for puuid, region in tqdm(seed_puuids.items(), desc="Match lists"):
            ids = await fetch_match_list(client, region, puuid)
            for mid in ids:
                if mid not in seen_match_ids:
                    all_match_ids[mid] = region
            match_ids_cache.write_text(json.dumps(all_match_ids), encoding="utf-8")
        print(f"[phase 2] {len(all_match_ids)} match IDs ready to fetch details for.")
    else:
        print(f"\n[phase 2] Cache is already well-populated. Skipping re-fetch of seed players.")
        # Filter completed matches out of cache
        all_match_ids = {k: v for k, v in all_match_ids.items() if k not in seen_match_ids}

    # --- Step 3: Fetch match details ---
    print("\n[phase 3] Fetching match details...")
    for match_id, region in tqdm(all_match_ids.items(), desc="Match details"):
        if match_id in seen_match_ids:
            continue
        url = f"{BASE_URL}/valorant/v4/match/{region}/{match_id}"
        data = await client.get(url)
        if data:
            save_match_json(RAW_DIR, match_id, data)
            seen_match_ids.add(match_id)

    # --- Step 3b: Snowball — find high-elo PUUIDs from collected matches ---
    print("\n[snowball] Scanning collected matches for recurring PUUIDs...")
    snowball = snowball_puuids(RAW_DIR, min_appearances=3)
    print(f"[snowball] {len(snowball)} high-elo PUUIDs found (appeared in 3+ matches)")

    # Fetch match lists for snowballed PUUIDs not already seeded
    new_puuids = snowball - set(seed_puuids.keys())
    print(f"[snowball] Fetching match lists for {len(new_puuids)} new PUUIDs...")
    
    snowball_match_ids: dict[str, str] = {}
    snowball_cache = PROCESSED_DIR / "snowball_match_ids.json"
    
    if snowball_cache.exists():
        snowball_match_ids = json.loads(snowball_cache.read_text(encoding="utf-8"))
        print(f"[snowball] Loaded {len(snowball_match_ids)} snowball match IDs from cache.")

    for puuid in tqdm(list(new_puuids)[:2000], desc="Snowball match lists"):
        # Guess region from existing matches — default na
        ids = await fetch_match_list(client, "na", puuid)
        if not ids:
            ids = await fetch_match_list(client, "eu", puuid)
        for mid in ids:
            if mid not in seen_match_ids:
                snowball_match_ids[mid] = "na"
        
        # Save cache dynamically so progress isn't lost if stopped
        snowball_cache.write_text(json.dumps(snowball_match_ids), encoding="utf-8")

    print(f"[snowball] {len(snowball_match_ids)} total snowball match IDs to fetch")

    for match_id, region in tqdm(snowball_match_ids.items(), desc="Snowball details"):
        if match_id in seen_match_ids:
            continue
        url = f"{BASE_URL}/valorant/v4/match/{region}/{match_id}"
        data = await client.get(url)
        if data:
            save_match_json(RAW_DIR, match_id, data)
            seen_match_ids.add(match_id)

    # --- Step 4: Parse all raw matches to CSV ---
    print("\n[phase 4] Parsing all matches to rounds.csv...")
    csv_path = PROCESSED_DIR / "rounds.csv"
    fieldnames = [
        "match_id", "map", "round_num", "t_color", "round_winner",
        "plant_site", "plant_time_ms", "t_loadout_total",
        "first_kill_time_ms", "first_kill_victim_team",
        "t_score_start", "ct_score_start",
    ]

    total_rows = 0
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for path in tqdm(list(RAW_DIR.glob("*.json")), desc="Parsing"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                rows = parse_match_to_rows(data)
                writer.writerows(rows)
                total_rows += len(rows)
            except Exception as e:
                print(f"\n  [parse error] {path.name}: {e}")

    await client.close()
    print(f"\n[done] {total_rows} rounds written to {csv_path}")
    print(f"       {len(seen_match_ids)} total matches collected")


if __name__ == "__main__":
    asyncio.run(main())
