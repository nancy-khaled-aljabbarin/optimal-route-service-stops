"""Evaluate Dalili on 30 real-world-style descriptions with GPS ground truth."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pandas as pd

from address_engine import AddressEngine


PROJECT_DIR = Path(__file__).resolve().parent.parent
POIS_PATH = PROJECT_DIR / "data" / "processed" / "pois_clean.csv"
OUTPUT_DIR = PROJECT_DIR / "data" / "processed"

CASES = [
    (1,"بيرزيت","جامعة بيرزيت","ادخل بيرزيت وكمل باتجاه الجامعة، المدخل الرئيسي واضح.",31.96004,35.18197),
    (2,"بيرزيت","جامعة بيرزيت","إذا وصلت بيرزيت، اتجه للمنطقة الجامعية، الجامعة على التلة.",31.96004,35.18197),
    (3,"بيرزيت","جامعة بيرزيت","من الطريق الرئيسي كمل باتجاه الجامعة، واسأل عن البوابة الرئيسية.",31.96004,35.18197),
    (4,"بيرزيت","متحف فلسطين","بعد ما توصل منطقة الجامعة، كمل باتجاه شارع المتحف، المبنى الكبير على التلة.",31.96005,35.18241),
    (5,"بيرزيت","متحف فلسطين","اتجه ناحية الجامعة، وبعدها اسأل عن المتحف الموجود فوق التلة.",31.96005,35.18241),
    (6,"بيرزيت","متحف فلسطين","إذا دخلت بيرزيت من جهة الجامعة، كمل باتجاه المتحف والحدائق حواليه.",31.96005,35.18241),
    (7,"جفنا","كنيسة جفنا","لما تدخل جفنا كمل باتجاه البلدة القديمة، الكنيسة قريبة من المنطقة القديمة.",31.96285,35.21527),
    (8,"جفنا","كنيسة جفنا","من وسط جفنا اتجه للبيوت القديمة، واسأل عن الكنيسة.",31.96285,35.21527),
    (9,"جفنا","كنيسة جفنا","بعد مدخل جفنا كمل باتجاه المركز، المكان قريب من المباني القديمة.",31.96285,35.21527),
    (10,"الطيبة","كنيسة القديس جورج","في الطيبة القديمة، روح باتجاه المنطقة التاريخية عند الكنيسة.",31.953324,35.301472),
    (11,"الطيبة","كنيسة القديس جورج","ادخل الطيبة وكمل باتجاه الجزء القديم، الكنيسة هناك.",31.953324,35.301472),
    (12,"الطيبة","كنيسة القديس جورج","من وسط الطيبة اتجه للمباني التاريخية واسأل عن الكنيسة القديمة.",31.953324,35.301472),
    (13,"عابود","وسط عابود","بعد ما تدخل عابود، كمل باتجاه وسط البلد والبيوت القديمة.",32.0155,35.06892),
    (14,"عابود","وسط عابود","اتجه شمال غرب رام الله لعابود، وبعد المدخل اسأل عن المركز.",32.0155,35.06892),
    (15,"عابود","وسط عابود","إذا وصلت عابود من الطريق الرئيسي، كمل باتجاه البلدة القديمة.",32.0155,35.06892),
    (16,"بيتين","برج بيتين الأثري","اتجه باتجاه بيتين، الموقع الأثري موجود خارج مركز البلدة.",31.92267,35.24483),
    (17,"بيتين","برج بيتين الأثري","بعد دخول منطقة بيتين، كمل باتجاه الموقع الأثري القديم.",31.92267,35.24483),
    (18,"بيتين","برج بيتين الأثري","اسأل عن برج بيتين، الموقع قريب من البلدة ومبانيها القديمة.",31.92267,35.24483),
    (19,"دير دبوان","وسط دير دبوان","بعد ما تدخل دير دبوان، كمل باتجاه وسط البلدة.",31.91134,35.26891),
    (20,"دير دبوان","وسط دير دبوان","من جهة رام الله الشرقية اتجه لدير دبوان وبعدها للمركز.",31.91134,35.26891),
    (21,"دير دبوان","وسط دير دبوان","لما توصل البلدة اسأل عن البلدية أو وسط البلد.",31.91134,35.26891),
    (22,"سنجل","وسط سنجل","اتجه شمال رام الله باتجاه سنجل، وبعد الدخول كمل للوسط.",32.03279,35.26461),
    (23,"سنجل","وسط سنجل","إذا وصلت سنجل، اسأل عن وسط البلد والمنطقة التجارية.",32.03279,35.26461),
    (24,"سنجل","وسط سنجل","بعد مدخل سنجل كمل باتجاه المركز بين المحلات والمباني.",32.03279,35.26461),
    (25,"سلواد","وسط سلواد","اتجه شمال شرق رام الله باتجاه سلواد، وبعد المدخل كمل للوسط.",31.97508,35.26245),
    (26,"سلواد","وسط سلواد","إذا وصلت سلواد، اسأل عن وسط البلد وكمل باتجاه المنطقة المركزية.",31.97508,35.26245),
    (27,"سلواد","وسط سلواد","من الطريق الرئيسي ادخل سلواد واتجه باتجاه البلدية والمركز.",31.97508,35.26245),
    (28,"بيتونيا","وسط بيتونيا","ادخل بيتونيا من جهة رام الله وكمل باتجاه وسط المدينة.",31.89660,35.17048),
    (29,"بيتونيا","وسط بيتونيا","إذا وصلت بيتونيا، اتجه للمنطقة التجارية ووسط البلد.",31.89660,35.17048),
    (30,"بيتونيا","وسط بيتونيا","بعد مدخل بيتونيا كمل باتجاه المركز، بين المحلات والشوارع الرئيسية.",31.89660,35.17048),
]


def distance_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    radius = 6_371_008.8
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dlat = p2 - p1
    dlon = math.radians(lon2 - lon1)
    value = math.sin(dlat / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dlon / 2) ** 2
    return 2 * radius * math.asin(math.sqrt(min(1.0, value)))


def main() -> None:
    engine = AddressEngine(POIS_PATH)
    rows: list[dict[str, object]] = []

    for case_id, locality, target, text, true_lat, true_lon in CASES:
        result = engine.resolve(text, top_k=3)
        candidates = list(result.get("candidates", []))
        distances = [
            distance_m(true_lat, true_lon, float(candidate["lat"]), float(candidate["lon"]))
            for candidate in candidates
        ]
        top1_error = distances[0] if distances else float("nan")
        top3_error = min(distances) if distances else float("nan")
        digital_resolution = (
            "direct"
            if distances and top1_error <= 100
            else "one_digital_choice"
            if distances and top3_error <= 100
            else "request_pin"
        )
        rows.append({
            "case_id": case_id,
            "locality": locality,
            "target": target,
            "address_text": text,
            "true_lat": true_lat,
            "true_lon": true_lon,
            "predicted_name": candidates[0]["name"] if candidates else None,
            "predicted_lat": candidates[0]["lat"] if candidates else None,
            "predicted_lon": candidates[0]["lon"] if candidates else None,
            "action": result.get("status"),
            "confidence": result.get("confidence"),
            "understanding_coverage": result.get("understanding_coverage"),
            "top1_error_m": round(top1_error, 1) if distances else None,
            "top3_error_m": round(top3_error, 1) if distances else None,
            "top1_within_100m": bool(distances and top1_error <= 100),
            "top3_within_100m": bool(distances and top3_error <= 100),
            "top1_within_300m": bool(distances and top1_error <= 300),
            "top3_within_300m": bool(distances and top3_error <= 300),
            "digital_resolution": digital_resolution,
        })

    details = pd.DataFrame(rows)
    summary = {
        "descriptions": len(details),
        "unique_destinations": int(details["target"].nunique()),
        "top1_within_100m_rate": round(float(details["top1_within_100m"].mean()), 4),
        "top3_within_100m_rate": round(float(details["top3_within_100m"].mean()), 4),
        "top1_within_300m_rate": round(float(details["top1_within_300m"].mean()), 4),
        "top3_within_300m_rate": round(float(details["top3_within_300m"].mean()), 4),
        "median_top1_error_m": round(float(details["top1_error_m"].median()), 1),
        "actions": {str(k): int(v) for k, v in details["action"].value_counts().items()},
        "digital_resolution": {
            str(k): int(v) for k, v in details["digital_resolution"].value_counts().items()
        },
        "digitally_resolvable_within_top3_100m_rate": round(
            float(details["top3_within_100m"].mean()), 4
        ),
        "over_90_required_successes_out_of_30": 28,
        "warning": "GPS field-style benchmark; verify provenance. It does not measure call/time reduction.",
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    details_path = OUTPUT_DIR / "field_evaluation_30_details.csv"
    summary_path = OUTPUT_DIR / "field_evaluation_30_summary.json"
    details.to_csv(details_path, index=False, encoding="utf-8-sig")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"Details: {details_path}")
    print(f"Summary: {summary_path}")


if __name__ == "__main__":
    main()
