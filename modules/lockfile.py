import os
import base64
from pathlib import Path

class LockfileManager:
    def __init__(self):
        self.lockfile_path = self._find_lockfile()
        self.port = None
        self.password = None
        self.basic_auth = None

    def _find_lockfile(self):
        """Locate the Valorant/Riot Client lockfile."""
        # Standard location for Riot Client lockfile on Windows
        local_app_data = os.getenv('LOCALAPPDATA')
        if not local_app_data:
            return None
        
        path = Path(local_app_data) / "Riot Games" / "Riot Client" / "Config" / "lockfile"
        if path.exists():
            return path
        
        # Fallback: check common installation paths? 
        # Usually it's in the Riot Client config dir.
        return None

    def update_credentials(self):
        """Read the lockfile and update port/password."""
        if not self.lockfile_path or not self.lockfile_path.exists():
            self.lockfile_path = self._find_lockfile()
            if not self.lockfile_path:
                return False

        try:
            with open(self.lockfile_path, 'r') as f:
                content = f.read()
                # Format: name:pid:port:password:protocol
                parts = content.split(':')
                if len(parts) >= 4:
                    self.port = parts[2]
                    self.password = parts[3]
                    
                    auth_str = f"riot:{self.password}"
                    encoded_auth = base64.b64encode(auth_str.encode()).decode()
                    self.basic_auth = f"Basic {encoded_auth}"
                    return True
        except Exception as e:
            print(f"Error reading lockfile: {e}")
            
        return False

    def get_api_base_url(self):
        if self.port:
            return f"https://127.0.0.1:{self.port}"
        return None

    def get_headers(self):
        return {
            "Authorization": self.basic_auth,
            "Content-Type": "application/json"
        }

if __name__ == "__main__":
    lm = LockfileManager()
    if lm.update_credentials():
        print(f"Found Lockfile! Port: {lm.port}")
    else:
        print("Lockfile not found. Is Valorant running?")
