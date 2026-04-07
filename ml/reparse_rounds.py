import json
import csv
from pathlib import Path
from tqdm import tqdm
from collect import parse_match_to_rows

RAW_DIR = Path("../data/raw/matches").resolve()
PROCESSED_DIR = Path("../data/processed").resolve()

def main():
    if not RAW_DIR.exists():
        print(f"Directory not found: {RAW_DIR}")
        return

    csv_path = PROCESSED_DIR / "rounds.csv"
    
    rows = []
    
    files = list(RAW_DIR.glob("*.json"))
    print(f"Found {len(files)} raw match files. Parsing agents and rounds...")
    for path in tqdm(files, desc="Parsing"):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            match_rows = parse_match_to_rows(data)
            rows.extend(match_rows)
        except Exception as e:
            continue
            
    if not rows:
        print("[warn] No valid rows parsed.")
        return

    fieldnames = list(rows[0].keys())
    with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"[success] Wrote {len(rows)} enriched rounds to {csv_path}")

if __name__ == "__main__":
    main()
