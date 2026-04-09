# 🎯 Valorant T-Side Site Predictor

A high-fidelity machine learning system designed to predict the **next round's plant site** (A, B, or C) for the Attacking side, enabling Defenders to make data-driven rotations before the round even starts.

![System Preview](https://via.placeholder.com/800x400?text=Valorant+T-Side+Predictor+Dashboard)

## 🚀 The Core Innovation: MapExpert Ensemble
Instead of a single "one-size-fits-all" model, this system utilizes a **7-Expert Ensemble Architecture**. Each map (Bind, Breeze, Fracture, Haven, Lotus, Pearl, Split) has a dedicated, hyper-optimized model tuned to that map's specific rotation timings and plant distributions.

### Key Performance Highlights:
- **Baseline Accuracy**: ~58% - 64% (Consistently outperforms random guessing by 2x).
- **Inference Stability**: Handles 3-site maps (Haven/Lotus) with specialized logic to account for higher complexity.
- **Anti-Leakage Engineering**: Rigorous data cleaning to ensure zero "future-leakage," providing an honest tactical evaluation.

---

## 🛠️ Tech Stack
- **ML Engine**: Python, XGBoost, Random Forest.
- **Optimization**: Optuna for distributed hyperparameter search.
- **API Backend**: FastAPI with pydantic validation.
- **Frontend**: Next.js (Dashboard for real-time inference).

---

## 📊 Features & Signals
The model analyzes high-level macro indicators including:
- **Economy Momentum**: Buying patterns (Eco, Force, Full) for both teams.
- **Temporal Memory**: 5-round sliding window of site history.
- **Winrate Drift**: Real-time site-specific win rates within the match.
- **Site Streaks**: Detection of T-side "forcing" behavior or "avoidance" tactics.

---

## 🏃 Getting Started

### 1. Prerequisites
- Python 3.9+
- Node.js 18+

### 2. Backend Setup
```bash
cd backend
pip install -r requirements.txt
uvicorn main:app --reload
```

### 3. Training the Ensemble (Optional)
To retrain the MapExperts on your own dataset:
```bash
cd ml
python collect.py        # Parse match data
python features.py       # Build tactical features
python train_production.py  # Train and bundle experts
```

---

## 📂 Project Structure
```text
├── backend/          # FastAPI predictor and schemas
├── frontend/         # Next.js Analytics Dashboard
├── ml/               # Training pipeline and MapExperts
│   ├── models/       # Bundled predictor (Artifacts)
│   ├── research/     # Diagnostics and HPO scripts
│   └── features.py   # Tactical signal engineering
└── data/             # Historical match logs
```

---

## ⚖️ License
MIT License - Created for educational and tactical analysis purposes.
