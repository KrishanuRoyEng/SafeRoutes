import json
import math
import re
import random
from pathlib import Path

import joblib
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

BASE_DIR = Path(__file__).resolve().parent
GRAPH_PATH = BASE_DIR / "data" / "indian_city.graphml"
PREPROCESSOR_PATH = BASE_DIR / "checkpoints" / "preprocessor.joblib"
MODEL_PATH = BASE_DIR / "checkpoints" / "saferoute_phys_lgbm.joblib"
CAL_PATH = BASE_DIR / "checkpoints" / "india_calibration.json"

INDIAN_SPEED_KMH = {
    "motorway": 90.0, "motorway_link": 60.0,
    "trunk": 70.0, "trunk_link": 50.0,
    "primary": 60.0, "primary_link": 45.0,
    "secondary": 50.0, "secondary_link": 40.0,
    "tertiary": 40.0, "tertiary_link": 35.0,
    "residential": 30.0, "unclassified": 30.0,
    "service": 20.0, "living_street": 20.0,
}
CONFLICT_MULT = {"turn_right": 25.0, "u_turn": 20.0, "going_ahead": 3.0, "turn_left": 1.5}
WEIGHTS = [0.0, 0.5, 1.5, 3.0, 6.0, 12.0, 25.0, 50.0]

app = FastAPI(title="SafeRoute-SLA API")


def safe_float(val, default=0.0):
    try:
        x = float(val)
        return default if (math.isnan(x) or math.isinf(x)) else x
    except (TypeError, ValueError):
        return default


def extract_street_name(edge_data):
    name = edge_data.get("name")
    if isinstance(name, list):
        name = " / ".join(str(n) for n in name if n)
    if name is None or (isinstance(name, float) and math.isnan(name)):
        return "Unnamed Road"
    s = str(name).strip()
    return s if s and s.lower() != "nan" else "Unnamed Road"


def extract_speed_kmh(edge_data):
    ms = edge_data.get("maxspeed")
    if isinstance(ms, list):
        ms = ms[0]
    if ms is not None:
        m = re.search(r"\d+", str(ms))
        if m:
            return float(np.clip(float(m.group()), 15.0, 120.0))
    hw = edge_data.get("highway", "residential")
    if isinstance(hw, list):
        hw = hw[0]
    return INDIAN_SPEED_KMH.get(str(hw), 30.0)


def angle_to_manoeuvre(b_in, b_out):
    diff = (b_out - b_in + 180.0) % 360.0 - 180.0
    if abs(diff) > 150.0:
        return "u_turn"
    if diff > 35.0:
        return "turn_right"
    if diff < -35.0:
        return "turn_left"
    return "going_ahead"


# --- Load Artifacts & Build Dual (Day + Night) Turn Graph on Startup ---
import warnings
import lightgbm as lgb
import sklearn.compose._column_transformer as _ct

# Compatibility shim for scikit-learn 1.6.x checkpoints loaded on 1.10+
if not hasattr(_ct, "_RemainderColsList"):
    class _RemainderColsList(list):
        pass
    _ct._RemainderColsList = _RemainderColsList

NUM_FEATURES = ["speed_kmh", "is_rural", "is_night_hour", "is_weekend", "unguarded_right_fast"]
CAT_FEATURES = ["manoeuvre_cat", "junc_ctrl_cat", "junc_det_cat", "road_type_cat", "light_cat"]
TXT_MODEL_PATH = BASE_DIR / "checkpoints" / "saferoute_phys_lgbm.txt"

# --- Load Artifacts & Build Dual (Day + Night) Turn Graph on Startup ---
print("[STARTUP] Loading SafeRoute-PhysLGBM checkpoint and Kolkata road graph...")
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    preprocessor = joblib.load(PREPROCESSOR_PATH)

num_pipe = preprocessor.named_transformers_["num"]
_imp_stats = np.asarray(num_pipe.named_steps["imp"].statistics_, dtype=np.float64)
_sc_mean = np.asarray(num_pipe.named_steps["sc"].mean_, dtype=np.float64)
_sc_scale = np.asarray(num_pipe.named_steps["sc"].scale_, dtype=np.float64)
_ohe_cats = preprocessor.named_transformers_["cat"].categories_

if TXT_MODEL_PATH.exists():
    _booster = lgb.Booster(model_file=str(TXT_MODEL_PATH))

    def _predict_raw(X_t: np.ndarray) -> np.ndarray:
        return np.asarray(_booster.predict(X_t), dtype=np.float64)
else:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _clf = joblib.load(MODEL_PATH)

    def _predict_raw(X_t: np.ndarray) -> np.ndarray:
        return _clf.predict_proba(X_t)[:, 1]

with open(CAL_PATH) as f:
    cal_cfg = json.load(f)

PLATT_A = float(cal_cfg["platt_a"])
PLATT_B = float(cal_cfg["platt_b"])
PI_UK = float(cal_cfg["pi_uk_val"])
PI_INDIA = float(cal_cfg["pi_india_morth_2025"])


def transform_turns(df_turns: pd.DataFrame) -> np.ndarray:
    X_num = df_turns[NUM_FEATURES].to_numpy(dtype=np.float64, copy=True)
    nan_mask = np.isnan(X_num)
    if nan_mask.any():
        X_num[nan_mask] = np.take(_imp_stats, np.where(nan_mask)[1])
    X_num = (X_num - _sc_mean) / _sc_scale

    cat_blocks = []
    for col, cats in zip(CAT_FEATURES, _ohe_cats):
        vals = df_turns[col].to_numpy()
        cat_blocks.append((vals[:, None] == np.asarray(cats)[None, :]).astype(np.float64))
    return np.hstack([X_num] + cat_blocks)


def predict_india_ksi(df_turns: pd.DataFrame) -> np.ndarray:
    X_t = transform_turns(df_turns)
    p_raw = np.clip(_predict_raw(X_t), 1e-6, 1.0 - 1e-6)
    p_uk = 1.0 / (1.0 + np.exp(-(PLATT_A * np.log(p_raw / (1.0 - p_raw)) + PLATT_B)))
    p_uk = np.clip(p_uk, 1e-5, 1.0 - 1e-5)
    r1 = PI_INDIA / PI_UK
    r0 = (1.0 - PI_INDIA) / (1.0 - PI_UK)
    return (p_uk * r1) / (p_uk * r1 + (1.0 - p_uk) * r0)


G = ox.load_graphml(GRAPH_PATH)
signal_nodes = {n for n, d in G.nodes(data=True) if d.get("highway") == "traffic_signals"}

turn_keys = []
day_records = []
night_records = []

for v in G.nodes():
    in_edges = list(G.in_edges(v, keys=True, data=True))
    out_edges = list(G.out_edges(v, keys=True, data=True))
    deg = len(set([u for u, _, _, _ in in_edges] + [w for _, w, _, _ in out_edges]))
    is_sig = v in signal_nodes
    j_ctrl = "signalized" if is_sig else ("midblock" if deg <= 2 else "uncontrolled_giveway")
    j_det = "midblock" if deg <= 2 else ("t_junction" if deg == 3 else "crossroads")

    for u, _, k1, d1 in in_edges:
        for _, w, k2, d2 in out_edges:
            if u == w:
                continue
            man = angle_to_manoeuvre(safe_float(d1.get("bearing")), safe_float(d2.get("bearing")))
            spd = max(extract_speed_kmh(d1), extract_speed_kmh(d2))
            is_oneway = str(d2.get("oneway", False)).lower() == "true"
            rtype = "one_way" if is_oneway else ("dual_carriageway" if spd >= 60 else "single_carriageway")
            lit_tag = str(d2.get("lit", "")).lower()
            t_sec = max(1.0, safe_float(d2.get("travel_time"), 10.0))
            unguarded_fast = int(man == "turn_right" and not is_sig and spd >= 45)

            turn_keys.append(((u, v, k1), (v, w, k2), v, t_sec, man, is_sig, spd))
            base_rec = {
                "manoeuvre_cat": man,
                "junc_ctrl_cat": j_ctrl,
                "junc_det_cat": j_det,
                "road_type_cat": rtype,
                "speed_kmh": spd,
                "is_rural": 0,
                "is_weekend": 0,
                "unguarded_right_fast": unguarded_fast,
            }
            day_records.append({**base_rec, "light_cat": "daylight", "is_night_hour": 0})
            night_records.append({
                **base_rec,
                "light_cat": "dark_lit" if lit_tag == "yes" else "dark_unlit",
                "is_night_hour": 1,
            })

p_day = predict_india_ksi(pd.DataFrame(day_records))
p_night = predict_india_ksi(pd.DataFrame(night_records))

DG_full = nx.DiGraph()
for (e1, e2, jnode, t_sec, man, is_sig, spd), pd_val, pn_val in zip(turn_keys, p_day, p_night):
    mult = CONFLICT_MULT[man] * (0.45 if is_sig else 1.0) * (1.3 if spd >= 60 else 1.0)
    DG_full.add_edge(
        e1, e2,
        junction_node=jnode,
        travel_time=t_sec,
        risk_day=float(pd_val) * mult,
        risk_night=float(pn_val) * mult,
        p_ksi_day=float(pd_val),
        p_ksi_night=float(pn_val),
        manoeuvre=man,
        is_sig=is_sig,
        speed_kmh=spd,
        unguarded_right=int(man == "turn_right" and not is_sig),
    )

# Restrict to largest strongly connected component so every map click is routable
largest_scc = max(nx.strongly_connected_components(DG_full), key=len)
DG = DG_full.subgraph(largest_scc).copy()

# Build fast coordinate lookup for valid start/end road nodes
node_to_start_edge = {}
node_to_end_edge = {}
for e in DG.nodes():
    u, v, _ = e
    node_to_start_edge.setdefault(u, e)
    node_to_end_edge.setdefault(v, e)

valid_start_nodes = [(n, float(G.nodes[n]["y"]), float(G.nodes[n]["x"])) for n in node_to_start_edge]
valid_end_nodes = [(n, float(G.nodes[n]["y"]), float(G.nodes[n]["x"])) for n in node_to_end_edge]

lats = [y for _, y, _ in valid_start_nodes]
lons = [x for _, _, x in valid_start_nodes]
MAP_CENTER = [float(np.mean(lats)), float(np.mean(lons))]
PILOT_BOUNDS = [[float(min(lats)), float(min(lons))], [float(max(lats)), float(max(lons))]]


def snap_to_edge(lat: float, lon: float, is_start: bool):
    pool = valid_start_nodes if is_start else valid_end_nodes
    cos_lat = math.cos(math.radians(lat))
    best_n = min(pool, key=lambda item: (item[1] - lat) ** 2 + ((item[2] - lon) * cos_lat) ** 2)
    edge = node_to_start_edge[best_n[0]] if is_start else node_to_end_edge[best_n[0]]
    return edge, [best_n[1], best_n[2]]


def eval_path(path, risk_key: str, ksi_key: str):
    tt = 0.0
    rk = 0.0
    rt = 0
    dist_m = 0.0
    max_ksi = 0.0
    turn_risks = []
    hazards = {}

    # Add first segment distance & time
    u0, v0, k0 = path[0]
    d0 = G[u0][v0][k0]
    dist_m += safe_float(d0.get("length"), 0.0)
    tt += max(1.0, safe_float(d0.get("travel_time"), 5.0))

    for i in range(len(path) - 1):
        e_data = DG[path[i]][path[i + 1]]
        tt += e_data["travel_time"]
        rk += e_data[risk_key]
        rt += e_data["unguarded_right"]
        max_ksi = max(max_ksi, e_data[ksi_key])
        turn_risks.append(round(e_data[risk_key], 3))

        u, v, k = path[i + 1]
        out_edata = G[u][v][k]
        dist_m += safe_float(out_edata.get("length"), 0.0)

        if e_data["unguarded_right"]:
            jn = e_data["junction_node"]
            hazards[jn] = {
                "lat": float(G.nodes[jn]["y"]),
                "lon": float(G.nodes[jn]["x"]),
                "road_name": extract_street_name(out_edata),
                "speed_kmh": e_data["speed_kmh"],
                "p_ksi": round(e_data[ksi_key], 3),
                "risk_score": round(e_data[risk_key], 2),
            }

    return {
        "path": path,
        "time_sec": tt,
        "risk": rk,
        "unguarded_rights": rt,
        "dist_km": dist_m / 1000.0,
        "max_ksi": max_ksi,
        "turn_risks": turn_risks,
        "hazards": hazards,
    }


def path_to_coords(path):
    coords = []
    for u, v, k in path:
        edata = G[u][v][k]
        geom = edata.get("geometry")
        if geom is not None:
            pts = [[float(y), float(x)] for x, y in geom.coords]
        else:
            pts = [
                [float(G.nodes[u]["y"]), float(G.nodes[u]["x"])],
                [float(G.nodes[v]["y"]), float(G.nodes[v]["x"])],
            ]
        if coords and pts and coords[-1] == pts[0]:
            coords.extend(pts[1:])
        else:
            coords.extend(pts)
    return coords


def compute_routes(start_edge, end_edge, sla_budget_sec: float, night: bool):
    risk_key = "risk_night" if night else "risk_day"
    ksi_key = "p_ksi_night" if night else "p_ksi_day"

    fast_path = nx.shortest_path(DG, start_edge, end_edge, weight="travel_time")
    fast_eval = eval_path(fast_path, risk_key, ksi_key)

    candidates = [fast_eval]
    for w in WEIGHTS[1:]:
        p = nx.shortest_path(
            DG, start_edge, end_edge,
            weight=lambda u, v, d, w=w, rk=risk_key: d["travel_time"] + w * d[rk],
        )
        candidates.append(eval_path(p, risk_key, ksi_key))

    feasible = [c for c in candidates if (c["time_sec"] - fast_eval["time_sec"]) <= sla_budget_sec]
    best_safe = min(feasible, key=lambda c: c["risk"]) if feasible else fast_eval

    avoided_hazards = [
        h for jn, h in fast_eval["hazards"].items()
        if jn not in best_safe["hazards"]
    ]
    risk_red_pct = (
        (fast_eval["risk"] - best_safe["risk"]) / fast_eval["risk"] * 100.0
        if fast_eval["risk"] > 0 else 0.0
    )

    return {
        "fastest": {
            "coords": path_to_coords(fast_eval["path"]),
            "time_sec": round(fast_eval["time_sec"], 1),
            "dist_km": round(fast_eval["dist_km"], 2),
            "risk_score": round(fast_eval["risk"], 1),
            "unguarded_rights": fast_eval["unguarded_rights"],
            "max_p_ksi": round(fast_eval["max_ksi"], 3),
            "turn_risks": fast_eval["turn_risks"],
        },
        "safe": {
            "coords": path_to_coords(best_safe["path"]),
            "time_sec": round(best_safe["time_sec"], 1),
            "dist_km": round(best_safe["dist_km"], 2),
            "risk_score": round(best_safe["risk"], 1),
            "unguarded_rights": best_safe["unguarded_rights"],
            "max_p_ksi": round(best_safe["max_ksi"], 3),
            "turn_risks": best_safe["turn_risks"],
        },
        "delta": {
            "extra_sec": round(best_safe["time_sec"] - fast_eval["time_sec"], 1),
            "risk_reduction_pct": round(risk_red_pct, 1),
            "rights_avoided": fast_eval["unguarded_rights"] - best_safe["unguarded_rights"],
        },
        "avoided_hazards": avoided_hazards,
        "mode": "night" if night else "day",
        "sla_budget_sec": sla_budget_sec,
    }


def find_showcase_preset():
    rng = random.Random(42)
    nodes = list(DG.nodes())
    best_pair = None
    best_score = -1.0
    for _ in range(80):
        s, t = rng.sample(nodes, 2)
        try:
            res = compute_routes(s, t, sla_budget_sec=60.0, night=True)
        except nx.NetworkXNoPath:
            continue
        if res["fastest"]["time_sec"] < 120 or res["fastest"]["unguarded_rights"] < 3:
            continue
        score = res["delta"]["risk_reduction_pct"] + 12.0 * res["delta"]["rights_avoided"]
        if score > best_score and res["delta"]["rights_avoided"] >= 2:
            best_score = score
            u_s = s[0]
            v_t = t[1]
            best_pair = {
                "start": [float(G.nodes[u_s]["y"]), float(G.nodes[u_s]["x"])],
                "end": [float(G.nodes[v_t]["y"]), float(G.nodes[v_t]["x"])],
            }
    if best_pair is None:
        return {"start": [MAP_CENTER[0] - 0.008, MAP_CENTER[1] - 0.008], "end": [MAP_CENTER[0] + 0.008, MAP_CENTER[1] + 0.008]}
    return best_pair


def build_presets(showcase):
    presets = [{"label": "Showcase Corridor", **showcase}]
    rng = random.Random(108)
    nodes = list(DG.nodes())
    med_best = None
    med_score = -1.0
    short_best = None
    short_score = -1.0

    for _ in range(120):
        s, t = rng.sample(nodes, 2)
        try:
            res = compute_routes(s, t, sla_budget_sec=60.0, night=True)
        except nx.NetworkXNoPath:
            continue
        ft = res["fastest"]["time_sec"]
        ra = res["delta"]["rights_avoided"]
        rr = res["delta"]["risk_reduction_pct"]
        if ra < 1:
            continue
        pair = {
            "start": [float(G.nodes[s[0]]["y"]), float(G.nodes[s[0]]["x"])],
            "end": [float(G.nodes[t[1]]["y"]), float(G.nodes[t[1]]["x"])],
        }
        if 180.0 <= ft <= 340.0 and ra >= 2:
            sc = rr + 10.0 * ra
            if sc > med_score:
                med_score = sc
                med_best = pair
        elif 75.0 <= ft < 180.0 and ra >= 1:
            sc = rr + 10.0 * ra
            if sc > short_score:
                short_score = sc
                short_best = pair

    if med_best:
        presets.append({"label": "Cross-Arterial Delivery", **med_best})
    else:
        presets.append({
            "label": "Cross-Arterial Delivery",
            "start": [MAP_CENTER[0] - 0.006, MAP_CENTER[1] - 0.005],
            "end": [MAP_CENTER[0] + 0.005, MAP_CENTER[1] + 0.006],
        })
    if short_best:
        presets.append({"label": "Short Urban Hop", **short_best})
    else:
        presets.append({
            "label": "Short Urban Hop",
            "start": [MAP_CENTER[0] - 0.003, MAP_CENTER[1] + 0.002],
            "end": [MAP_CENTER[0] + 0.003, MAP_CENTER[1] - 0.002],
        })
    return presets


SHOWCASE_PRESET = find_showcase_preset()
PRESETS = build_presets(SHOWCASE_PRESET)
print(f"[READY] Turn-graph: {DG.number_of_nodes():,} segments, {DG.number_of_edges():,} ML-scored turns.")


@app.get("/")
def serve_index():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/api/meta")
def get_meta():
    return {
        "center": MAP_CENTER,
        "pilot_bounds": PILOT_BOUNDS,
        "segments": DG.number_of_nodes(),
        "turns": DG.number_of_edges(),
        "pi_india": PI_INDIA,
        "preset": SHOWCASE_PRESET,
        "presets": PRESETS,
    }


@app.get("/api/route")
def get_route(
    start_lat: float = Query(...),
    start_lon: float = Query(...),
    end_lat: float = Query(...),
    end_lon: float = Query(...),
    sla_budget_sec: float = Query(60.0, ge=0.0, le=180.0),
    night: bool = Query(True),
):
    s_edge, s_snap = snap_to_edge(start_lat, start_lon, is_start=True)
    e_edge, e_snap = snap_to_edge(end_lat, end_lon, is_start=False)
    if s_edge == e_edge:
        raise HTTPException(status_code=400, detail="Pickup and drop points are too close.")
    result = compute_routes(s_edge, e_edge, sla_budget_sec=sla_budget_sec, night=night)
    result["snapped_start"] = s_snap
    result["snapped_end"] = e_snap
    return result