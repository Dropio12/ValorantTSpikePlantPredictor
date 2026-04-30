import tkinter as tk

class HUDOverlay:
    def __init__(self):
        self.root = tk.Tk()
        self.root.title("ValoPredictor HUD")
        
        # Transparent & Always on Top
        self.root.attributes("-topmost", True)
        self.root.attributes("-alpha", 0.8)  # Semi-transparent
        self.root.overrideredirect(True)      # Remove window decorations
        
        # Position: Bottom Right
        screen_width = self.root.winfo_screenwidth()
        screen_height = self.root.winfo_screenheight()
        width, height = 250, 100
        x = screen_width - width - 50
        y = screen_height - height - 50
        self.root.geometry(f"{width}x{height}+{x}+{y}")
        
        self.root.configure(bg="#1e1e2e")
        
        self.title_label = tk.Label(
            self.root, text="SITE PREDICTION", 
            fg="#cdd6f4", bg="#1e1e2e", font=("Orbitron", 10, "bold")
        )
        self.title_label.pack(pady=5)
        
        self.prob_label = tk.Label(
            self.root, text="Waiting for 1st Kill...", 
            fg="#fab387", bg="#1e1e2e", font=("Orbitron", 12)
        )
        self.prob_label.pack(pady=5)

    def update_probs(self, probabilities):
        """
        Update the UI with site probabilities.
        Example: {"A": 0.65, "B": 0.35}
        """
        text = " | ".join([f"{site}: {int(p*100)}%" for site, p in probabilities.items()])
        self.prob_label.config(text=text, fg="#a6e3a1")

    def run(self):
        self.root.mainloop()

    def update_window(self):
        self.root.update_idletasks()
        self.root.update()

if __name__ == "__main__":
    hud = HUDOverlay()
    hud.update_probs({"A": 0.72, "B": 0.28})
    hud.run()
