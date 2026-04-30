import cv2
import numpy as np
import mss
import json
from pathlib import Path

class MapMapper:
    def __init__(self, resolution=(1920, 1080)):
        self.res = resolution
        self.sct = mss.mss()
        
        # Mini-map ROI: Top Left
        self.minimap_roi = {
            "top": int(self.res[1] * 0.03),
            "left": int(self.res[0] * 0.02),
            "width": int(self.res[0] * 0.15),
            "height": int(self.res[1] * 0.26)
        }
        
        # Load Centroids
        self.centroids_path = Path(__file__).parent.parent / "data" / "processed" / "site_centroids.json"
        self.centroids = {}
        if self.centroids_path.exists():
            with open(self.centroids_path, "r") as f:
                self.centroids = json.load(f)

    def capture_minimap(self):
        screenshot = self.sct.grab(self.minimap_roi)
        img = np.array(screenshot)
        return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)

    def resolve_site(self, map_name):
        """
        Estimates the current site based on mini-map analysis.
        This is a placeholder for a more advanced template matching of the mini-map.
        For now, it returns the closest site based on a 'Center of Map' assumption
        or mock data until vision is fully calibrated.
        """
        img = self.capture_minimap()
        
        # TODO: Locate the player icon on the mini-map
        # For the prototype, we assume we can resolve the site name.
        
        return "UNKNOWN"

    def get_coords_from_pixel(self, x_px, y_px, map_name):
        """
        Converts mini-map pixel coordinates to game (x, y).
        Requires per-map scale and offset calibration.
        """
        # Placeholder for calibration constants
        return 0, 0

if __name__ == "__main__":
    mapper = MapMapper()
    print("Testing mini-map capture...")
    img = mapper.capture_minimap()
    cv2.imwrite("test_minimap.png", img)
    print("Saved test_minimap.png")
