import json
import os
from pathlib import Path
from collections import defaultdict

def find_centroids():
    data_dir = Path(__file__).parent.parent / "data"
    raw_dir = data_dir / "raw" / "matches"
    processed_dir = data_dir / "processed"
    
    if not raw_dir.exists():
        print(f"Directory {raw_dir} does not exist.")
        return

    # map -> site -> list of (x, y)
    site_coords = defaultdict(lambda: defaultdict(list))

    match_files = list(raw_dir.glob("*.json"))
    print(f"Processing {len(match_files)} matches...")

    for match_file in match_files:
        try:
            with open(match_file, 'r', encoding='utf-8') as f:
                content = json.load(f)
                
            # Handle Henrik API v4 structure
            data = content.get('data')
            if not data:
                continue
                
            match_map = data.get('metadata', {}).get('map', {}).get('name')
            if not match_map:
                continue
                
            rounds = data.get('rounds', [])
            for r in rounds:
                plant = r.get('plant')
                if plant and plant.get('site') and plant.get('location'):
                    site = plant['site']
                    loc = plant['location']
                    if loc.get('x') is not None and loc.get('y') is not None:
                        site_coords[match_map][site].append((loc['x'], loc['y']))
                        
        except Exception as e:
            print(f"Error processing {match_file.name}: {e}")

    # Calculate averages
    centroids = {}
    for map_name, sites in site_coords.items():
        centroids[map_name] = {}
        for site, coords in sites.items():
            avg_x = sum(c[0] for c in coords) / len(coords)
            avg_y = sum(c[1] for c in coords) / len(coords)
            centroids[map_name][site] = {"x": int(avg_x), "y": int(avg_y), "count": len(coords)}
            print(f"  {map_name} - Site {site}: ({int(avg_x)}, {int(avg_y)}) based on {len(coords)} plants")

    # Save to file
    output_path = processed_dir / "site_centroids.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(centroids, f, indent=4)
    print(f"\nSaved centroids to {output_path}")

if __name__ == "__main__":
    find_centroids()
