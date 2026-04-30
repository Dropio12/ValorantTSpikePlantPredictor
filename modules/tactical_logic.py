import httpx
import time
from .lockfile import LockfileManager
from .vision_observer import VisionObserver
from .map_mapper import MapMapper

class TacticalLogic:
    def __init__(self):
        self.lockfile = LockfileManager()
        self.vision = VisionObserver()
        self.mapper = MapMapper()
        self.current_side = None
        self.first_kill_detected = False
        self.map_name = None

    async def get_game_state(self):
        """Fetches current map and team side from Local API."""
        if not self.lockfile.update_credentials():
            return None
            
        url = f"{self.lockfile.get_api_base_url()}/chat/v5/participants"
        async with httpx.AsyncClient(verify=False) as client:
            try:
                resp = await client.get(url, headers=self.lockfile.get_headers())
                if resp.status_code == 200:
                    data = resp.json()
                    # Placeholder for parsing side and map
                    # In a real scenario, we'd use /presence/v1/presences
                    return data
            except Exception as e:
                print(f"API Error: {e}")
        return None

    async def run_cycle(self):
        """The main tactical loop."""
        # 1. Update side at round start (Simplified)
        if self.current_side is None:
            # Mocking CT side for now as per user request
            self.current_side = "CT"
            print("[Tactical] Initialized as CT side.")

        # 2. Monitor for first kill if CT
        if self.current_side == "CT" and not self.first_kill_detected:
            detected, side = self.vision.detect_kill()
            if detected:
                self.first_kill_detected = True
                print("[Tactical] 1st Kill Detected! Resolving Site...")
                
                # 3. Resolve Site via Mini-map
                site = self.mapper.resolve_site(self.map_name)
                print(f"[Tactical] Kill localized to: {site}")
                
                # 4. Return feature to orchestrator
                return {
                    "event": "first_kill",
                    "site": site,
                    "victim_team": "T" # Assumption for now
                }
        
        return None

    def reset_round(self):
        self.first_kill_detected = False
