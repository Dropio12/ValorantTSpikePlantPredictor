# Valorant Site Prediction: AutoResearch Program

## Objective
Find a way to use high-Elo data to predict the T-side attack site better than the current 50/50 baseline. Break the plateau by discovering complex meta-patterns.

## Target Metric
- **LogLoss**: Primary metric. Lower is better.
- **Why?**: LogLoss penalizes overconfident wrong predictions and rewards accurate probability estimates, which is essential for betting-style site prediction.

## Search Space (Inspiration for Experiments)
1. **Agent Synergies**: Look for combinations of agents (e.g., Cypher + Killjoy on defense might force T-side to a specific site).
2. **Round History (Time-Series)**: 
    - "Persistence": If they went A 3 times, do they go B?
    - "Momentum": Do they return to the site where they just won?
3. **Economic Pressure**:
    - Do Attacker/Defender credit levels correlate with site complexity?
    - Do they go for "Fast A" on eco rounds?
4. **Map Specifics**:
    - Map-dependent features (e.g., Lotus with 3 sites, Sunset with heavy mid control).
    - Map ID is already encoded, but interaction terms are missing.

## Constraints
- **Stable Evaluator**: Do NOT modify `ml/research/prepare.py`.
- **Ratchet Pattern**: 
    1. Create a branch for the experiment.
    2. Modify `ml/research/train.py` (features or hyperparams).
    3. Run the experiment.
    4. If LogLoss < Current Best, merge into base branch (`autoresearch/valorant-baseline`).
    5. Log all attempts in `ml/research/results.tsv`.

## The Simplicity Criterion
Prefer features that have high impact with low complexity. Avoid "over-engineering" unless it provides a massive LogLoss drop (>0.01).
