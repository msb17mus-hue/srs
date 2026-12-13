"""
San3a (صنعة) - shared pricing logic.

Used by BOTH the notebook (srs_clean_with_modeling.ipynb) and the Streamlit app (app.py),
so the hourly rates, the commission and the price formula exist in exactly one place.

    Labor cost     = hourly rate x predicted working hours
    App commission = labor cost x 15%
    Customer total = labor cost + commission
"""
from __future__ import annotations

import math

import pandas as pd

COMMISSION_RATE = 0.15

# Agreed hourly rates (EGP / hour) - the initial estimates divided by 2.
HOURLY_RATES = {
    "ac_repair": 141.67,
    "appliance_repair": 91.67,
    "carpentry": 158.33,
    "cleaning": 81.25,
    "delivery": 35.00,
    "electrical": 160.00,
    "furniture_assembly": 140.00,
    "furniture_moving": 187.50,
    "locksmith": 200.00,
    "painting": 65.63,
    "pest_control": 191.67,
    "plumbing": 160.00,
    "roof_leak_repair": 143.75,
    "satellite_installation": 150.00,
    # it_support has no agreed hourly rate yet, so it is intentionally NOT priced.
}
PROVISIONAL_RATES: set[str] = set()


def calculate_service_price(service_type, working_hours, hourly_rates=None, commission_rate=COMMISSION_RATE):
    """Labor cost, commission and customer total (EGP) for a given number of working hours."""
    rates = HOURLY_RATES if hourly_rates is None else hourly_rates
    if service_type not in rates:
        raise ValueError(f"No hourly rate for service: {service_type!r}")
    if working_hours is None or not isinstance(working_hours, (int, float)) or not math.isfinite(working_hours):
        raise ValueError("working_hours must be a finite number")
    if working_hours <= 0:
        raise ValueError("working_hours must be greater than zero")
    rate = float(rates[service_type])
    labor = rate * working_hours
    commission = labor * commission_rate
    return {
        "hourly_rate_egp": round(rate, 2),
        "working_hours": round(float(working_hours), 2),
        "labor_cost_egp": round(labor, 2),
        "app_commission_egp": round(commission, 2),
        "customer_total_egp": round(labor + commission, 2),
    }


def predict_duration(artifact, service_type):
    """Predicted job duration in minutes (plus the usual 10th-90th percentile range) for a service."""
    if service_type not in artifact["categories"]["service_type"]:
        raise ValueError(f"Unknown service: {service_type!r}")
    # The current model only needs service_type. Other request-time fields (if a
    # future model uses them) are filled with their first known category.
    row = {"service_type": service_type}
    for col in artifact["feature_cols"]:
        if col != "service_type":
            row[col] = artifact["categories"][col][0]
    x = pd.DataFrame([row])[artifact["feature_cols"]]
    minutes = float(artifact["model"].predict(x)[0])
    if not math.isfinite(minutes) or minutes <= 0:
        raise ValueError(f"Model returned an invalid duration for {service_type!r}: {minutes}")
    lo, hi = artifact["duration_range_by_service"][service_type]
    return {"duration_minutes": minutes, "range_low_minutes": float(lo), "range_high_minutes": float(hi)}


MIN_TASK_MINUTES = 5.0
MAX_TASK_MINUTES = 24 * 60.0


def estimate_task_duration(artifact, service_type, task_typical_minutes,
                           service_reference_minutes, complexity_factor=1.0):
    """Hybrid task duration in minutes.

    * The service-level baseline is the ML prediction trained on REAL completed
      jobs (``predict_duration``).
    * The task-level shape comes from ``job_catalog.csv``: how long this task
      usually takes compared with the average task of the same service.
    * ``complexity_factor`` is the transparent difficulty adjustment
      (0.90 / 1.00 / 1.25).

    Only the service baseline is learned from data; the task ratio and the
    difficulty factor are reference-based, not trained.
    """
    for name, value in (("task_typical_minutes", task_typical_minutes),
                        ("service_reference_minutes", service_reference_minutes),
                        ("complexity_factor", complexity_factor)):
        if value is None or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be a positive finite number")
    base = predict_duration(artifact, service_type)
    task_ratio = float(task_typical_minutes) / float(service_reference_minutes)
    scale = task_ratio * float(complexity_factor)
    minutes = min(max(base["duration_minutes"] * scale, MIN_TASK_MINUTES), MAX_TASK_MINUTES)
    low = min(max(base["range_low_minutes"] * scale, MIN_TASK_MINUTES), minutes)
    high = max(min(base["range_high_minutes"] * scale, MAX_TASK_MINUTES), minutes)
    return {
        "duration_minutes": minutes,
        "range_low_minutes": low,
        "range_high_minutes": high,
        "ml_service_minutes": base["duration_minutes"],
        "task_ratio": task_ratio,
        "complexity_factor": float(complexity_factor),
        "scale_factor": scale,
    }


def quote_task(artifact, service_type, task_typical_minutes, service_reference_minutes,
               complexity_factor=1.0):
    """Full quote for a concrete task: hybrid duration -> hours -> labor -> commission -> total."""
    rates = artifact.get("hourly_rates", HOURLY_RATES)
    rate_c = artifact.get("commission_rate", COMMISSION_RATE)
    d = estimate_task_duration(artifact, service_type, task_typical_minutes,
                               service_reference_minutes, complexity_factor)
    out = calculate_service_price(service_type, d["duration_minutes"] / 60, rates, rate_c)
    out["duration_minutes"] = round(d["duration_minutes"], 1)
    low = calculate_service_price(service_type, d["range_low_minutes"] / 60, rates, rate_c)
    high = calculate_service_price(service_type, d["range_high_minutes"] / 60, rates, rate_c)
    out["range_low_minutes"] = round(d["range_low_minutes"], 1)
    out["range_high_minutes"] = round(d["range_high_minutes"], 1)
    out["total_low_egp"] = low["customer_total_egp"]
    out["total_high_egp"] = high["customer_total_egp"]
    out["rate_is_provisional"] = service_type in PROVISIONAL_RATES
    out["ml_service_minutes"] = round(d["ml_service_minutes"], 1)
    out["task_ratio"] = round(d["task_ratio"], 4)
    out["complexity_factor"] = d["complexity_factor"]
    out["scale_factor"] = round(d["scale_factor"], 4)
    return out


def quote(artifact, service_type):
    """Full quote: predicted duration -> hours -> labor -> commission -> customer total (+ price range)."""
    rates = artifact.get("hourly_rates", HOURLY_RATES)
    rate_c = artifact.get("commission_rate", COMMISSION_RATE)
    d = predict_duration(artifact, service_type)
    out = calculate_service_price(service_type, d["duration_minutes"] / 60, rates, rate_c)
    out["duration_minutes"] = round(d["duration_minutes"], 1)
    low = calculate_service_price(service_type, d["range_low_minutes"] / 60, rates, rate_c)
    high = calculate_service_price(service_type, d["range_high_minutes"] / 60, rates, rate_c)
    out["range_low_minutes"] = round(d["range_low_minutes"], 1)
    out["range_high_minutes"] = round(d["range_high_minutes"], 1)
    out["total_low_egp"] = low["customer_total_egp"]
    out["total_high_egp"] = high["customer_total_egp"]
    out["rate_is_provisional"] = service_type in PROVISIONAL_RATES
    return out
