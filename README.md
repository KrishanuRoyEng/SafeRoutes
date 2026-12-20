# SafeRoute-SLA

**SLA-bounded, conflict-aware routing for Indian two-wheeler gig-delivery fleets.**  
*IIT Madras CoERS Hackathon — Theme 02: Vulnerable Road User (Two-Wheeler) Safety*

SafeRoute-SLA replaces pure ETA-minimizing navigation with a bounded-regret turn-graph router. Within a configurable delivery SLA budget (`+0s` to `+120s`), it trades minor travel-time margins for large reductions in unguarded right-turn exposure across opposing traffic and high-speed night corridors.

---

## Architecture & ML Innovation

1. **Physics-Constrained Severity Model (`SafeRoute_PhysLGBM`)**
   - Trained on **86,633 left-hand-drive two-wheeler crash records** (2021–2023 train, 2024 validation, 2025 holdout test) with **5× fatal / 2× serious** sample weighting.
   - Enforces monotonic domain constraints:
     - `+1` (monotone increasing risk): `speed_kmh`, `is_rural`, `is_night_hour`, `light_cat_dark_unlit`, `manoeuvre_cat_turn_right`, `unguarded_right_fast`
     - `-1` (monotone decreasing risk): `light_cat_daylight`, `manoeuvre_cat_turn_left`
2. **Calibration & India Prior-Shift Adaptation (`checkpoints/india_calibration.json`)**
   - Platt sigmoid calibration (`a = 0.8936`, `b = -0.6919`) improves holdout Brier score from `0.234` (LogisticRegression) / `0.220` (unconstrained LightGBM) to **`0.217`**.
   - Bayes prior-shift adaptation maps UK validation base rate (`π_UK = 0.3406`) to **MoRTH 2025 Indian two-wheeler severity prior (`π_India = 0.62`)** without retraining.
3. **Left-Hand-Drive Turn-Graph Router (`app.py`)**
   - Loads OpenStreetMap Kolkata (`data/indian_city.graphml`) into a dual day/night turn-expanded directed graph (**7,826 road segments**, **13,813 ML-scored turns**).
   - Combines calibrated `P_India(KSI)` with left-hand-drive conflict multipliers (`turn_right: 25.0`, `u_turn: 20.0`, `going_ahead: 3.0`, `turn_left: 1.5`; `0.45×` when signalized; `1.3×` when `speed >= 60 km/h`).
   - Sweeps Pareto risk weights `[0.0, 0.5, 1.5, 3.0, 6.0, 12.0, 25.0, 50.0]` and selects the lowest-risk route within `sla_budget_sec` of the fastest ETA path.

---

## Verified Results

### 2025 Holdout Model Comparison (`artifacts/metrics_summary.csv`)

| Model | Val ROC-AUC | Test ROC-AUC | Test PR-AUC | Test F1 | Test Brier |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **SafeRoute_PhysLGBM** | **0.6916** | **0.6677** | **0.5345** | **0.5820** | **0.2170** |
| XGBoost | 0.6907 | 0.6689 | 0.5391 | 0.5823 | 0.2314 |
| RandomForest | 0.6921 | 0.6680 | 0.5385 | 0.5810 | 0.2318 |
| LightGBM | 0.6900 | 0.6672 | 0.5332 | 0.5822 | 0.2199 |
| LogisticRegression | 0.6924 | 0.6663 | 0.5311 | 0.5807 | 0.2336 |

### Safety-Invariant Verification (`artifacts/verification_report.json`)
- **5/6 strict monotonicity & domain-invariant tests passed** (`6/6` non-inverted).
- *Note on T4:* T4 compares conditional KSI severity given a crash already occurred on the same 50 km/h uncontrolled crossroads (`delta = 0.0`); routing exposure between right turns and left turns is differentiated at the turn-graph layer via `CONFLICT_MULT` (`25.0` vs. `1.5`).

### 50-Trip Pareto SLA Benchmark (`artifacts/routing_benchmark.csv`)

| SLA Budget | Avg Extra Time | Avg ML Risk Cut | Avg Unguarded Rights Avoided |
| :---: | :---: | :---: | :---: |
| `+30s` | `+9.0s` | `-12.1%` | `2.28` |
| `+60s` | `+23.9s` | `-18.5%` | `3.30` |
| `+90s` | `+47.1s` | `-24.9%` | `4.62` |
| `+120s` | `+57.6s` | `-27.1%` | `4.98` |

---

## Quickstart (Local Run)

**Bash / Zsh:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload
```

**Fish Shell:**
```fish
python3 -m venv .venv
source .venv/bin/activate.fish
pip install -r requirements.txt
uvicorn app:app --reload
```

Open **`http://127.0.0.1:8000`** in your browser.

---

## Honest Failure Modes & v2 Scope (CoERS Rule 02)

- **Night Lighting (`lit` tags):** OpenStreetMap `lit` coverage in Indian cities is incomplete; missing tags default to `dark_unlit` in night mode, which is conservative but may overestimate risk on newly lit corridors.
- **Rain / Monsoon & Waterlogging:** Weather APIs and monsoon waterlogging overlays are **scoped to v2** and are **not live in v1**.
- **Rural & Peri-Urban Roads:** Sparse OSM geometry, unmarked speed breakers, and stray cattle are not represented in urban OSM graph attributes.
- **UK-to-India Behavioral Gap:** STATS19 reflects UK compliance norms; Indian traffic behaviors (wrong-side riding, variable helmet compliance, mixed-lane encroachment) are only approximated through the `π_India = 0.62` prior shift.
- **Zero-Retrain eDAR / Sanjaya Hook:** Replacing `pi_india_morth_2025` in `checkpoints/india_calibration.json` with corridor-specific **eDAR / Sanjaya** KSI priors immediately recalibrates all 13,813 turn probabilities on startup with zero model retraining.

---

## Data & Open-Source Attributions (CoERS Rule 01)

- **UK Department for Transport (DfT):** STATS19 Road Safety Data (2021–2025)
- **Ministry of Road Transport and Highways (MoRTH), Govt. of India:** *Road Accidents in India* (2025) prior calibration
- **OpenStreetMap & OSMnx:** Kolkata road network topology and street metadata
- **Libraries & Basemaps:** LightGBM, scikit-learn, NetworkX, FastAPI, Uvicorn, Shapely, Leaflet 1.9.4, CARTO Dark Matter / Labels, Esri World Imagery
