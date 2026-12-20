import gc
import json
import math
import os
import random
import re
import warnings
from pathlib import Path

import joblib
import lightgbm as lgb
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
import sklearn.compose._column_transformer as _ct
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse

BASE_DIR = Path(__file__).resolve().parent
PREPROCESSOR_PATH = BASE_DIR / "checkpoints" / "preprocessor.joblib"
MODEL_PATH = BASE_DIR / "checkpoints" / "saferoute_phys_lgbm.joblib"
TXT_MODEL_PATH = BASE_DIR / "checkpoints" / "saferoute_phys_lgbm.txt"
CAL_PATH = BASE_DIR / "checkpoints" / "india_calibration.json"

CITY_CONFIGS = {
    "kolkata": {
        "id": "kolkata",
        "name": "Kolkata",
        "subtitle": "Salt Lake / Sector V",
        "graph_path": BASE_DIR / "data" / "indian_city.graphml",
        "center": (22.5797, 88.4143),
        "dist": 2200,
    },
    "chennai": {
        "id": "chennai",
        "name": "Chennai",
        "subtitle": "Guindy / Adyar · IITM Corridor",
        "graph_path": BASE_DIR / "data" / "chennai.graphml",
        "center": (13.0067, 80.2206),
        "dist": 2200,
    },
    "bengaluru": {
        "id": "bengaluru",
        "name": "Bengaluru",
        "subtitle": "Indiranagar / Koramangala",
        "graph_path": BASE_DIR / "data" / "bengaluru.graphml",
        "center": (12.9716, 77.6412),
        "dist": 2200,
    },
}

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


def extract_edge_label(edge_data):
    for key in ("name", "ref"):
        val = edge_data.get(key)
        if isinstance(val, list):
            val = " / ".join(str(v).strip() for v in val if v and str(v).strip().lower() != "nan")
        if val is not None and not (isinstance(val, float) and math.isnan(val)):
            s = str(val).strip()
            if s and s.lower() != "nan":
                return s
    return None


def extract_highway_class(edge_data):
    hw = edge_data.get("highway", "residential")
    if isinstance(hw, list):
        hw = hw[0]
    s = str(hw).replace("_link", "").replace("_", " ").strip().lower()
    return s.title() if s else "Road"


def build_junction_label(in_edata, out_edata, j_det: str) -> str:
    n_in = extract_edge_label(in_edata)
    n_out = extract_edge_label(out_edata)
    if n_in and n_out:
        return n_in if n_in == n_out else f"{n_in} \u2192 {n_out}"
    if n_in or n_out:
        return n_in or n_out
    hw = extract_highway_class(out_edata)
    j_map = {
        "t_junction": "T-Junction",
        "crossroads": "Crossroads",
        "midblock": "Lane Turn",
    }
    suffix = j_map.get(j_det, "Junction")
    if hw == "Residential" and suffix == "Lane Turn":
        return "Residential Lane Turn"
    return f"{hw} {suffix}"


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


# Compatibility shim for scikit-learn 1.6.x checkpoints loaded on 1.10+
if not hasattr(_ct, "_RemainderColsList"):
    class _RemainderColsList(list):
        pass
    _ct._RemainderColsList = _RemainderColsList

NUM_FEATURES = ["speed_kmh", "is_rural", "is_night_hour", "is_weekend", "unguarded_right_fast"]
CAT_FEATURES = ["manoeuvre_cat", "junc_ctrl_cat", "junc_det_cat", "road_type_cat", "light_cat"]

print("[STARTUP] Loading SafeRoute-PhysLGBM checkpoint...")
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


def snap_to_edge(ctx: dict, lat: float, lon: float, is_start: bool):
    pool = ctx["valid_start_nodes"] if is_start else ctx["valid_end_nodes"]
    cos_lat = math.cos(math.radians(lat))
    best_n = min(pool, key=lambda item: (item[1] - lat) ** 2 + ((item[2] - lon) * cos_lat) ** 2)
    edge = ctx["node_to_start_edge"][best_n[0]] if is_start else ctx["node_to_end_edge"][best_n[0]]
    return edge, [best_n[1], best_n[2]]


def eval_path(ctx: dict, path, risk_key: str, ksi_key: str):
    G = ctx["G"]
    DG = ctx["DG"]
    tt = 0.0
    rk = 0.0
    rt = 0
    dist_m = 0.0
    max_ksi = 0.0
    turn_risks = []
    hazards = {}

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

        in_u, in_v, in_k = path[i]
        in_edata = G[in_u][in_v][in_k]
        u, v, k = path[i + 1]
        out_edata = G[u][v][k]
        dist_m += safe_float(out_edata.get("length"), 0.0)

        if e_data["unguarded_right"]:
            jn = e_data["junction_node"]
            j_type = e_data["junction_type"]
            hazards[jn] = {
                "lat": float(G.nodes[jn]["y"]),
                "lon": float(G.nodes[jn]["x"]),
                "road_name": build_junction_label(in_edata, out_edata, j_type),
                "highway": extract_highway_class(out_edata),
                "junction_type": j_type,
                "manoeuvre": e_data["manoeuvre"],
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


def path_to_coords(G, path):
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


def compute_routes(ctx: dict, start_edge, end_edge, sla_budget_sec: float, night: bool):
    DG = ctx["DG"]
    G = ctx["G"]
    risk_key = "risk_night" if night else "risk_day"
    ksi_key = "p_ksi_night" if night else "p_ksi_day"

    fast_path = nx.shortest_path(DG, start_edge, end_edge, weight="travel_time")
    fast_eval = eval_path(ctx, fast_path, risk_key, ksi_key)

    candidates = [fast_eval]
    for w in WEIGHTS[1:]:
        p = nx.shortest_path(
            DG, start_edge, end_edge,
            weight=lambda u, v, d, w=w, rk=risk_key: d["travel_time"] + w * d[rk],
        )
        candidates.append(eval_path(ctx, p, risk_key, ksi_key))

    feasible = [c for c in candidates if (c["time_sec"] - fast_eval["time_sec"]) <= sla_budget_sec]
    best_safe = min(feasible, key=lambda c: c["risk"]) if feasible else fast_eval

    avoided_hazards = sorted(
        (h for jn, h in fast_eval["hazards"].items() if jn not in best_safe["hazards"]),
        key=lambda h: h["risk_score"],
        reverse=True,
    )
    risk_red_pct = (
        (fast_eval["risk"] - best_safe["risk"]) / fast_eval["risk"] * 100.0
        if fast_eval["risk"] > 0 else 0.0
    )

    return {
        "fastest": {
            "coords": path_to_coords(G, fast_eval["path"]),
            "time_sec": round(fast_eval["time_sec"], 1),
            "dist_km": round(fast_eval["dist_km"], 2),
            "risk_score": round(fast_eval["risk"], 1),
            "unguarded_rights": fast_eval["unguarded_rights"],
            "max_p_ksi": round(fast_eval["max_ksi"], 3),
            "turn_risks": fast_eval["turn_risks"],
        },
        "safe": {
            "coords": path_to_coords(G, best_safe["path"]),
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


def build_city_presets(ctx: dict):
    DG = ctx["DG"]
    G = ctx["G"]
    center = ctx["center"]
    rng = random.Random(42)
    nodes = sorted(DG.nodes())

    showcase_best = None
    showcase_score = -1.0
    med_best = None
    med_score = -1.0
    short_best = None
    short_score = -1.0

    for _ in range(160):
        s, t = rng.sample(nodes, 2)
        try:
            res = compute_routes(ctx, s, t, sla_budget_sec=60.0, night=True)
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
        sc = rr + 12.0 * ra
        if ft >= 220.0 and ra >= 2 and sc > showcase_score:
            showcase_score = sc
            showcase_best = pair
        elif 150.0 <= ft < 260.0 and ra >= 2 and sc > med_score:
            med_score = sc
            med_best = pair
        elif 70.0 <= ft < 150.0 and ra >= 1 and sc > short_score:
            short_score = sc
            short_best = pair

    cross_preset = {
        "label": "Cross-Arterial Delivery",
        **(med_best or showcase_best or {
            "start": [center[0] - 0.006, center[1] - 0.005],
            "end": [center[0] + 0.005, center[1] + 0.006],
        }),
    }
    showcase_preset = {
        "label": "Showcase Corridor",
        **(showcase_best or med_best or {
            "start": [center[0] - 0.008, center[1] - 0.008],
            "end": [center[0] + 0.008, center[1] + 0.008],
        }),
    }
    short_preset = {
        "label": "Short Urban Hop",
        **(short_best or med_best or {
            "start": [center[0] - 0.003, center[1] + 0.002],
            "end": [center[0] + 0.003, center[1] - 0.002],
        }),
    }
    return [cross_preset, showcase_preset, short_preset]


def load_city_context(city_id: str) -> dict:
    cfg = CITY_CONFIGS[city_id]
    gpath = cfg["graph_path"]
    if gpath.exists():
        print(f"[CITY] Loading {cfg['name']} graph from {gpath.name}...")
        G = ox.load_graphml(gpath)
    else:
        print(f"[CITY] Downloading {cfg['name']} OSM drive graph around {cfg['center']}...")
        G = ox.graph_from_point(cfg["center"], dist=cfg["dist"], network_type="drive")
        G = ox.add_edge_speeds(G, fallback=30.0)
        G = ox.add_edge_travel_times(G)
        G = ox.add_edge_bearings(G)
        gpath.parent.mkdir(parents=True, exist_ok=True)
        ox.save_graphml(G, gpath)
        print(f"[CITY] Saved {cfg['name']} graph to {gpath.name}.")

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

                turn_keys.append(((u, v, k1), (v, w, k2), v, t_sec, man, is_sig, spd, j_det))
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
    for (e1, e2, jnode, t_sec, man, is_sig, spd, j_det), pd_val, pn_val in zip(turn_keys, p_day, p_night):
        mult = CONFLICT_MULT[man] * (0.45 if is_sig else 1.0) * (1.3 if spd >= 60 else 1.0)
        DG_full.add_edge(
            e1, e2,
            junction_node=jnode,
            junction_type=j_det,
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

    largest_scc = max(nx.strongly_connected_components(DG_full), key=len)
    DG = DG_full.subgraph(largest_scc).copy()

    node_to_start_edge = {}
    node_to_end_edge = {}
    for e in sorted(DG.nodes()):
        u, v, _ = e
        node_to_start_edge.setdefault(u, e)
        node_to_end_edge.setdefault(v, e)

    valid_start_nodes = [(n, float(G.nodes[n]["y"]), float(G.nodes[n]["x"])) for n in node_to_start_edge]
    valid_end_nodes = [(n, float(G.nodes[n]["y"]), float(G.nodes[n]["x"])) for n in node_to_end_edge]

    lats = [y for _, y, _ in valid_start_nodes]
    lons = [x for _, _, x in valid_start_nodes]
    map_center = [float(np.mean(lats)), float(np.mean(lons))]
    pilot_bounds = [[float(min(lats)), float(min(lons))], [float(max(lats)), float(max(lons))]]

    ctx = {
        "id": city_id,
        "name": cfg["name"],
        "subtitle": cfg["subtitle"],
        "G": G,
        "DG": DG,
        "node_to_start_edge": node_to_start_edge,
        "node_to_end_edge": node_to_end_edge,
        "valid_start_nodes": valid_start_nodes,
        "valid_end_nodes": valid_end_nodes,
        "center": map_center,
        "pilot_bounds": pilot_bounds,
    }
    ctx["presets"] = build_city_presets(ctx)
    print(f"[READY] {cfg['name']}: {DG.number_of_nodes():,} segments, {DG.number_of_edges():,} ML-scored turns.")
    return ctx


CITY_GRAPHS: dict[str, dict] = {
    "kolkata": load_city_context("kolkata"),
}


def get_city_context(city: str) -> dict:
    key = city.lower().strip()
    if key not in CITY_CONFIGS:
        raise HTTPException(status_code=404, detail=f"Unknown city '{city}'. Choose kolkata, chennai, or bengaluru.")
    if key not in CITY_GRAPHS:
        if os.getenv("SINGLE_CITY_CACHE", "0") == "1":
            CITY_GRAPHS.clear()
            gc.collect()
        CITY_GRAPHS[key] = load_city_context(key)
    return CITY_GRAPHS[key]


@app.get("/health")
def health_check():
    return {"status": "ok", "cities_loaded": list(CITY_GRAPHS.keys())}


@app.get("/")
def serve_index():
    return FileResponse(BASE_DIR / "index.html")


@app.get("/api/meta")
def get_meta(city: str = Query("kolkata")):
    ctx = get_city_context(city)
    cities_meta = []
    for cid, cfg in CITY_CONFIGS.items():
        if cid in CITY_GRAPHS:
            c = CITY_GRAPHS[cid]
            cities_meta.append({
                "id": cid,
                "name": cfg["name"],
                "subtitle": cfg["subtitle"],
                "center": c["center"],
                "pilot_bounds": c["pilot_bounds"],
            })
        else:
            lat, lon = cfg["center"]
            cities_meta.append({
                "id": cid,
                "name": cfg["name"],
                "subtitle": cfg["subtitle"],
                "center": [lat, lon],
                "pilot_bounds": [[lat - 0.02, lon - 0.02], [lat + 0.02, lon + 0.02]],
            })

    return {
        "city": ctx["id"],
        "city_name": ctx["name"],
        "city_subtitle": ctx["subtitle"],
        "center": ctx["center"],
        "pilot_bounds": ctx["pilot_bounds"],
        "segments": ctx["DG"].number_of_nodes(),
        "turns": ctx["DG"].number_of_edges(),
        "pi_india": PI_INDIA,
        "preset": ctx["presets"][0],
        "presets": ctx["presets"],
        "cities": cities_meta,
    }


@app.get("/api/route")
def get_route(
    start_lat: float = Query(...),
    start_lon: float = Query(...),
    end_lat: float = Query(...),
    end_lon: float = Query(...),
    sla_budget_sec: float = Query(60.0, ge=0.0, le=180.0),
    night: bool = Query(True),
    city: str = Query("kolkata"),
):
    ctx = get_city_context(city)
    s_edge, s_snap = snap_to_edge(ctx, start_lat, start_lon, is_start=True)
    e_edge, e_snap = snap_to_edge(ctx, end_lat, end_lon, is_start=False)
    if s_edge == e_edge:
        raise HTTPException(status_code=400, detail="Pickup and drop points are too close.")
    result = compute_routes(ctx, s_edge, e_edge, sla_budget_sec=sla_budget_sec, night=night)
    result["snapped_start"] = s_snap
    result["snapped_end"] = e_snap
    result["city"] = ctx["id"]
    return result
