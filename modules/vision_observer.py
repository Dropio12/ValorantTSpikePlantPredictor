import mss
import numpy as np
import cv2
import time
from PIL import Image

class VisionObserver:
    def __init__(self, resolution=(1920, 1080)):
        self.res = resolution
        self.sct = mss.mss()
        
        # Define Regions of Interest (ROI)
        # Kill Feed: Top Right
        self.kill_feed_roi = {
            "top": int(self.res[1] * 0.05),
            "left": int(self.res[0] * 0.82),
            "width": int(self.res[0] * 0.17),
            "height": int(self.res[1] * 0.25)
        }
        
        # Color Thresholds (Gold/Cyan for T/CT usually depends on settings, 
        # but let's look for the standard "Kill" icon color or simply a change in pixels)
        self.last_frame = None

    def capture_roi(self, roi):
        """Grabs a screenshot of the specified ROI."""
        screenshot = self.sct.grab(roi)
        img = np.array(screenshot)
        # mss returns BGRA, convert to BGR for OpenCV
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)
        return img

    def detect_kill(self):
        """
        Detects if a new kill has appeared in the kill feed.
        This is a simplified version using frame differencing or color detection.
        """
        frame = self.capture_roi(self.kill_feed_roi)
        
        if self.last_frame is None:
            self.last_frame = frame
            return False, None

        # Simple difference to detect changes in the kill feed
        diff = cv2.absdiff(frame, self.last_frame)
        gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 25, 255, cv2.THRESH_BINARY)
        
        change_magnitude = np.sum(thresh)
        
        # If significant change, assume a kill appeared
        # Note: This is a placeholder for better skull-icon template matching
        kill_detected = change_magnitude > 50000 
        
        self.last_frame = frame
        
        if kill_detected:
            # We would normally do color analysis here to determine T-side
            # T-side colors: Gold/Cyan or Red depending on enemy highlight
            # For now, we return 'T' as a mock if we see typical T-side colors
            return True, "UNKNOWN"
            
        return False, None

if __name__ == "__main__":
    observer = VisionObserver()
    print("Monitoring kill feed... (Press Ctrl+C to stop)")
    try:
        while True:
            detected, side = observer.detect_kill()
            if detected:
                print(f"Kill detected! Initializing tactical check...")
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("Stopped.")
