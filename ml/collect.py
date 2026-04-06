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
RPM = 28  # requests per minute (safety margin below 30)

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
                    retry_after = int(resp.headers.get("Retry-After", 10))
                    print(f"\n  [rate limit] sleeping {retry_after}s")
                    await asyncio.sleep(retry_after)
                    continue
                if resp.status_code == 404:
                    return None
                if resp.status_code != 200:
                    print(f"\n  [warn] {resp.status_code} for {url}")
                    return None
                await asyncio.sleep(self._interval)
                return resp.json()
            except (httpx.ReadTimeout, httpx.ConnectError) as e:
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
    return [m["metadata"]["matchid"] for m in data["data"] if m.get("metadata", {}).get("matchid")]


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
        if rnd.get("round_num", 99) >= 12:
            break
        pe = rnd.get("plant_events") or {}
        if pe.get("plant_site"):
            # The planter is a T-side player
            planter = pe.get("planted_by") or {}
            team = planter.get("team")
            if team in ("Red", "Blue"):
                return team
            # Fallback: check player_stats for who has the plant via kill_events
            # Use plant_location's nearest player
            break  # can't determine from plant_events alone without planter field

    # Fallback: look at kill_events in early rounds — the team that gets
    # more "planting side" kills is likely T.  Use side-specific round endings instead.
    # If round ends with bomb_planted=True and winning_team X, X is T.
    for rnd in rounds:
        if rnd.get("round_num", 99) >= 12:
            break
        if rnd.get("bomb_planted") and rnd.get("winning_team"):
            # The winning team on a planted round is T (detonation) unless defused
            end_type = rnd.get("round_result", "")
            if "Defuse" not in end_type and "defuse" not in end_type:
                return rnd["winning_team"]

    # Last resort: not determinable
    return None


# ---------------------------------------------------------------------------
# Step 5: Parse rounds into CSV rows
# ---------------------------------------------------------------------------

def parse_match_to_rows(match_data: dict) -> list[dict]:
    """Convert a raw match JSON into a list of per-round dicts."""
    data = match_data.get("data", {})
    metadata = data.get("metadata", {})
    map_name = metadata.get("map", "unknown").lower()
    match_id = metadata.get("matchid", "")
    mode = metadata.get("mode", "")

    if mode.lower() not in ("competitive", "ranked"):
        return []

    rounds = data.get("rounds", [])
    if not rounds:
        return []

    # Sort by round_num to be safe
    rounds = sorted(rounds, key=lambda r: r.get("round_num", 0))

    t_color = derive_t_color(rounds)
    if t_color is None:
        # Can't determine sides — skip match
        return []

    ct_color = "Blue" if t_color == "Red" else "Red"

    rows = []
    t_score = 0
    ct_score = 0

    for rnd in rounds:
        rnd_num = rnd.get("round_num", -1)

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
        pe = rnd.get("plant_events") or {}
        plant_site = pe.get("plant_site") or "NONE"
        plant_time_ms = pe.get("plant_time_in_round") if pe.get("plant_site") else None

        # Economy: sum T-side player loadout values
        player_stats = rnd.get("player_stats", [])
        t_loadout_total = 0
        for ps in player_stats:
            team = (ps.get("player_team") or ps.get("team") or "").capitalize()
            if team == effective_t:
                econ = ps.get("economy", {})
                t_loadout_total += econ.get("loadout_value", 0)

        # First kill in the round
        kill_events = rnd.get("kill_events", [])
        first_kill_time_ms = None
        first_kill_victim_team = None
        if kill_events:
            kill_events_sorted = sorted(kill_events, key=lambda k: k.get("kill_time_in_round", 999999))
            fk = kill_events_sorted[0]
            first_kill_time_ms = fk.get("kill_time_in_round")
            victim_team = fk.get("victim_team", "")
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
        for p in puuids[:200]:
            seed_puuids[p] = region

    print(f"\n[seed] Total seed PUUIDs: {len(seed_puuids)}")

    # --- Step 2: Collect match IDs from seed players ---
    seen_match_ids = load_seen_ids(RAW_DIR)
    all_match_ids: dict[str, str] = {}  # match_id -> region

    print("\n[phase 2] Fetching match lists from seed players...")
    for puuid, region in tqdm(seed_puuids.items(), desc="Match lists"):
        ids = await fetch_match_list(client, region, puuid)
        for mid in ids:
            if mid not in seen_match_ids:
                all_match_ids[mid] = region

    print(f"[phase 2] {len(all_match_ids)} new match IDs to fetch")

    # --- Step 3: Fetch match details ---
    print("\n[phase 3] Fetching match details...")
    for match_id, region in tqdm(all_match_ids.items(), desc="Match details"):
        if match_id in seen_match_ids:
            continue
        url = f"{BASE_URL}/valorant/v3/match/{match_id}"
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
    for puuid in tqdm(list(new_puuids)[:500], desc="Snowball match lists"):
        # Guess region from existing matches — default na
        ids = await fetch_match_list(client, "na", puuid)
        if not ids:
            ids = await fetch_match_list(client, "eu", puuid)
        for mid in ids:
            if mid not in seen_match_ids:
                snowball_match_ids[mid] = "na"

    print(f"[snowball] {len(snowball_match_ids)} additional match IDs")

    for match_id, region in tqdm(snowball_match_ids.items(), desc="Snowball details"):
        if match_id in seen_match_ids:
            continue
        url = f"{BASE_URL}/valorant/v3/match/{match_id}"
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
