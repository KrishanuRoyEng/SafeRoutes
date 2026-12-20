# SafeRoute-SLA

**SLA-Bounded, Physics-Constrained Conflict Routing for Indian Two-Wheeler Gig Fleets**

---

## 1. Theme and problem

**Theme:** Theme 02 — Protecting Two-Wheeler Riders and Pedestrians

Two-wheelers account for 46.2% of road fatalities in India, and riders aged 18–45 represent 66.1% of deaths (MoRTH). A rapidly growing share of these daily kilometres is ridden by gig-economy delivery workers (food, quick-commerce, hyperlocal logistics) operating under tight delivery Service Level Agreements (SLAs).

Standard navigation APIs optimize exclusively for shortest ETA. In India's left-hand-drive traffic, fastest-path routing routinely funnels scooter riders into high-exposure conflict manoeuvres—especially **unguarded right turns across oncoming multi-lane traffic** and **unlit arterial corridors at night**—merely to save 20–45 seconds. Conversely, purely safety-first routing fails commercial adoption because large detours violate 10-to-20-minute delivery SLAs and penalize rider earnings.

**Problem Statement:** How can dispatch systems systematically cut severe two-wheeler crash exposure on real Indian road networks without breaking strict delivery time budgets or requiring new vehicle hardware?

---

## 2. Solution overview

**SafeRoute-SLA** is an open-source, SLA-bounded turn-conflict routing engine and interactive web cockpit tailored for Indian two-wheeler fleets.

### What it does

- **Turn-level severity scoring:** Converts OpenStreetMap road networks into turn-expanded directed graphs and scores every intersection manoeuvre using `SafeRoute_PhysLGBM`, a physics-constrained, India-calibrated crash-severity model.
- **Hard SLA-bounded optimization:** Accepts a rider or dispatcher's maximum extra time allowance (0s to 120s) and computes the lowest conflict-risk route that strictly satisfies the time cap, comparing it side-by-side against the standard fastest (ETA) path.
- **Lighting-aware night routing:** Dynamically penalizes unlit corridors (`Night · Unlit Risk` mode) where two-wheeler conspicuity and reaction margins drop sharply.
- **Interactive multi-metro cockpit:** Ships with three pre-cached Indian metro pilot zones (**Kolkata**, **Chennai**, and **Bengaluru**) on an India-locked Leaflet map, featuring turn-by-turn risk profiles and clickable bypassed hazard junctions.

### Who uses it

- **Primary deployers:** Routing and dispatch engineering teams at Indian gig-delivery platforms (Swiggy, Zomato, Blinkit, Zepto, Porter, Shadowfax) integrating `/api/route` as a drop-in microservice behind their existing rider apps at ₹0 hardware cost per vehicle.
- **Secondary stakeholders:** Municipal road safety teams and CoERS researchers auditing high-risk unguarded right-turn corridors via the bypassed-junction telemetry table.

---

## 3. How it works

### End-to-end architecture

```text
OpenStreetMap (.graphml) ──▶ Turn-Expanded Line Graph (u→v→w)
                                       │
                                       ▼
                        Geometry & Feature Extraction
                 (turn angle, speed km/h, signals, road class, lighting)
                                       │
                                       ▼
        SafeRoute_PhysLGBM (5x Fatal / 2x Serious + Monotonic Constraints)
                                       │
                                       ▼
             Platt Sigmoid Calibration ──▶ MoRTH-2025 Bayes Prior Shift
                                       │
                                       ▼
         Composite Turn Risk = P_India(KSI | crash) × LHD Conflict Multiplier
                                       │
                                       ▼
      Lagrangian SLA Solver (min risk s.t. Δt ≤ SLA_budget) ──▶ FastAPI + Leaflet UI
```
