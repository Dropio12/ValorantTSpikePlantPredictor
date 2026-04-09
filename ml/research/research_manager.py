import os
import csv
import time
from datetime import datetime
from pathlib import Path
import train  # Our refactored researcher

# ---------------------------------------------------------------------------
# BATCH DEFINITION: Specify the experiments to run
# ---------------------------------------------------------------------------
BATCH_02 = [
    {
        "id": "Exp 10",
        "name": "Rolling Trends (Memory)",
        "config": {"enable_rolling_trends": True}
    },
    {
        "id": "Exp 11",
        "name": "Combined Trends + Eco",
        "config": {"enable_rolling_trends": True, "enable_eco_features": True}
    },
    {
        "id": "Exp 12",
        "name": "Full Meta (Trends+Eco+Synergy)",
        "config": {
            "enable_rolling_trends": True,
            "enable_eco_features": True,
            "enable_agent_synergy": True
        }
    },
    {
        "id": "Exp 13",
        "name": "Optimized Full (MaxDepth 8)",
        "config": {
            "enable_rolling_trends": True,
            "enable_eco_features": True,
            "enable_agent_synergy": True,
            "hyperparams": {"max_depth": 8}
        }
    }
]

RESULTS_FILE = Path(__file__).parent / "results.tsv"

def log_result(exp_id, name, logloss, duration):
    """Append result to TSV log."""
    exists = RESULTS_FILE.exists()
    # Explicitly use encoding to avoid mess
    with open(RESULTS_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        if not exists:
            writer.writerow(["Date", "ID", "Name", "LogLoss", "Duration"])
        writer.writerow([
            datetime.now().strftime("%Y-%m-%d %H:%M"),
            exp_id,
            name,
            f"{logloss:.6f}",
            f"{duration:.2f}s"
        ])

def run_batch(experiments):
    """Execute all experiments in the batch."""
    print(f"\n🚀 Starting Batch 02 ({len(experiments)} tasks)...")
    print("-" * 60)
    
    best_loss = 999.0
    best_exp = None
    
    for exp in experiments:
        print(f"Running {exp['id']}: {exp['name']}...")
        try:
            loss, duration = train.run_experiment(exp['config'])
            log_result(exp['id'], exp['name'], loss, duration)
            print(f"  ✅ Result: {loss:.6f} ({duration:.2f}s)")
            
            if loss < best_loss:
                best_loss = loss
                best_exp = exp
        except Exception as e:
            print(f"  ❌ Failed: {e}")
            
    print("-" * 60)
    if best_exp:
        print(f"🏆 BATCH WINNER: {best_exp['id']} ({best_exp['name']}) with LogLoss: {best_loss:.6f}")
    else:
        print("⚠️ No successful experiments in this batch.")

if __name__ == "__main__":
    run_batch(BATCH_02)
