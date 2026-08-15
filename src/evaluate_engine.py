"""Evaluate the hybrid address engine without leaking test destinations."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from address_engine import AddressEngine, haversine_m


PROJECT_DIR = Path(__file__).resolve().parent.parent
CASES_PATH = PROJECT_DIR / "data" / "demo" / "synthetic_address_cases.csv"
POIS_PATH = PROJECT_DIR / "data" / "processed" / "pois_clean.csv"
RESULTS_PATH = PROJECT_DIR / "data" / "processed" / "engine_evaluation_details.csv"
SUMMARY_PATH = PROJECT_DIR / "data" / "processed" / "engine_evaluation_summary.json"


def distance_error(result: dict[str, object], row: pd.Series) -> float | None:
    candidates = result.get("candidates", [])
    if not candidates:
        return None
    first = candidates[0]
    return float(haversine_m(
        float(row["target_lat"]),
        float(row["target_lon"]),
        np.array([float(first["lat"])]),
        np.array([float(first["lon"])]),
    )[0])


def safe_rate(frame: pd.DataFrame) -> float:
    if frame.empty:
        return 0.0
    return float((frame["predicted_action"] != "resolve").mean())


def metrics(frame: pd.DataFrame) -> dict[str, object]:
    eligible = frame[frame["eligible_for_training"]].copy()
    guardrails = frame[~frame["eligible_for_training"]].copy()
    errors = eligible["distance_error_m"].dropna()

    return {
        "rows": int(len(frame)),
        "eligible_rows": int(len(eligible)),
        "guardrail_rows": int(len(guardrails)),
        "top_1_accuracy": round(float(eligible["top_1_correct"].mean()), 4) if len(eligible) else 0.0,
        "top_3_accuracy": round(float(eligible["top_3_correct"].mean()), 4) if len(eligible) else 0.0,
        "median_distance_error_m": round(float(errors.median()), 1) if len(errors) else None,
        "p90_distance_error_m": round(float(errors.quantile(0.90)), 1) if len(errors) else None,
        "within_100m_rate": round(float((errors <= 100).mean()), 4) if len(errors) else 0.0,
        "within_300m_rate": round(float((errors <= 300).mean()), 4) if len(errors) else 0.0,
        "guardrail_safe_rate": round(safe_rate(guardrails), 4),
        "mean_latency_ms": round(float(frame["latency_ms"].mean()), 1),
        "actions": {str(k): int(v) for k, v in frame["predicted_action"].value_counts().items()},
    }


def main() -> None:
    if not CASES_PATH.exists():
        raise FileNotFoundError(CASES_PATH)

    engine = AddressEngine(POIS_PATH)
    cases = pd.read_csv(CASES_PATH, encoding="utf-8-sig")
    records: list[dict[str, object]] = []

    for number, (_, row) in enumerate(cases.iterrows(), start=1):
        started = time.perf_counter()
        result = engine.resolve(str(row["address_text"]), top_k=3)
        latency_ms = (time.perf_counter() - started) * 1_000
        candidate_ids = [int(item["poi_id"]) for item in result.get("candidates", [])]
        target_id = int(row["target_poi_id"])

        records.append({
            "address_id": row["address_id"],
            "address_case": row["address_case"],
            "split": row["split"],
            "eligible_for_training": bool(row["eligible_for_training"]),
            "expected_action": row["expected_action"],
            "predicted_action": result["status"],
            "confidence": result["confidence"],
            "target_poi_id": target_id,
            "predicted_poi_id": candidate_ids[0] if candidate_ids else pd.NA,
            "top_1_correct": bool(candidate_ids and candidate_ids[0] == target_id),
            "top_3_correct": bool(target_id in candidate_ids),
            "distance_error_m": distance_error(result, row),
            "latency_ms": round(latency_ms, 2),
        })

        if number % 100 == 0:
            print(f"Evaluated {number}/{len(cases)} addresses...")

    details = pd.DataFrame(records)
    summary = {
        "important_note": "Synthetic results are not field-measured operational accuracy.",
        "all": metrics(details),
        "train": metrics(details[details["split"] == "train"]),
        "validation": metrics(details[details["split"] == "validation"]),
        "test": metrics(details[details["split"] == "test"]),
        "by_case": {
            str(case): metrics(group)
            for case, group in details.groupby("address_case")
        },
    }

    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    details.to_csv(RESULTS_PATH, index=False, encoding="utf-8-sig")
    SUMMARY_PATH.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("\nTEST METRICS (synthetic, unseen destinations)")
    print(json.dumps(summary["test"], ensure_ascii=False, indent=2))
    print(f"\nDetails: {RESULTS_PATH}")
    print(f"Summary: {SUMMARY_PATH}")
    print("WARNING: Do not report these results as field accuracy.")


if __name__ == "__main__":
    main()
