"""Offline-first hybrid Palestinian address resolution engine (v2).

The engine combines Arabic normalization, a small Palestinian dialect lexicon,
character TF-IDF retrieval, fuzzy name matching, locality evidence, POI type
evidence, and an uncertainty gate. Every returned coordinate is grounded in
the local OpenStreetMap POI file; the model never generates coordinates.
"""

from __future__ import annotations

import argparse
import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd
from rapidfuzz.fuzz import partial_ratio, token_set_ratio
from sklearn.feature_extraction.text import TfidfVectorizer


PROJECT_DIR: Final[Path] = Path(__file__).resolve().parent.parent
DEFAULT_POIS_PATH: Final[Path] = PROJECT_DIR / "data" / "processed" / "pois_clean.csv"

EARTH_RADIUS_KM: Final[float] = 6_371.0088
RETRIEVAL_LIMIT: Final[int] = 80
RESULT_LIMIT: Final[int] = 3

HIGH_CONFIDENCE: Final[float] = 0.78
MEDIUM_CONFIDENCE: Final[float] = 0.58
MIN_LOCALITY_SCORE: Final[float] = 0.72

LOCALITY_TYPES: Final[set[str]] = {
    "city", "town", "village", "hamlet", "neighbourhood", "suburb"
}

ARABIC_DIACRITICS = re.compile(r"[\u0617-\u061A\u064B-\u0652\u0670\u06D6-\u06ED]")
NON_WORD = re.compile(r"[^\w\u0600-\u06FF]+", flags=re.UNICODE)
SPACES = re.compile(r"\s+")

PALESTINIAN_LEXICON: Final[dict[str, str]] = {
    "بجنب": "قرب",
    "جنب": "قرب",
    "حد": "قرب",
    "بجانب": "قرب",
    "قريب من": "قرب",
    "قبال": "مقابل",
    "قباله": "مقابل",
    "قبالة": "مقابل",
    "ورا": "خلف",
    "وراء": "خلف",
    "عالسريع": "على الشارع الرئيسي",
    "عالشارع": "على الشارع",
    "كازيه": "محطه وقود",
    "كازية": "محطه وقود",
    "محطه بنزين": "محطه وقود",
    "محطة بنزين": "محطه وقود",
    "مني ماركت": "سوبر ماركت",
    "مينى ماركت": "سوبر ماركت",
    "دكان": "متجر",
    "كوفي شوب": "كافيه",
    "فارمسي": "صيدليه",
    "بالزبط": "",
    "بالضبط": "",
    "بشوي": "",
}

POI_TYPE_ALIASES: Final[dict[str, tuple[str, ...]]] = {
    "fuel": ("محطه وقود", "كازيه", "بنزين"),
    "pharmacy": ("صيدليه", "فارمسي"),
    "hospital": ("مستشفى", "مشفى", "مستوصف"),
    "supermarket": ("سوبر ماركت", "بقاله", "دكان", "متجر"),
    "place_of_worship": ("مسجد", "جامع", "كنيسه"),
    "restaurant": ("مطعم", "ماكولات"),
    "cafe": ("كافيه", "قهوه", "كوفي"),
    "school": ("مدرسه", "ثانويه"),
    "university": ("جامعه", "كليه"),
    "bank": ("بنك", "مصرف"),
    "bakery": ("مخبز", "فرن"),
    "apartment": ("اسكان", "عماره", "شقه", "سكن", "مجمع سكني"),
}

TYPE_COMPATIBILITY: Final[dict[str, set[str]]] = {
    "university": {"university", "college"},
    "hospital": {"hospital", "clinic", "doctors"},
    "supermarket": {"supermarket", "convenience", "department_store"},
    "apartment": {"apartment"},
}

LAST_MILE_PATTERN = re.compile(
    r"(?:المدخل|البوابه|بوابه|اطلع|انزل|اول\s+طلعه|اول\s+عماره|"
    r"العماره|الطابق|الشقه|ع(?:لى|ال)?\s*اليمين|ع(?:لى|ال)?\s*اليسار).*$"
)


@dataclass(frozen=True)
class Candidate:
    poi_id: int
    name: str
    poi_type: str
    lat: float
    lon: float
    score: float
    text_score: float
    fuzzy_score: float
    locality_score: float
    type_score: float
    distance_to_locality_m: int | None


def normalize_arabic(value: object) -> str:
    """Normalize Arabic and mixed-language text without destroying names."""

    if value is None or pd.isna(value):
        return ""

    text = str(value).strip().casefold().replace("ـ", "")
    text = ARABIC_DIACRITICS.sub("", text)
    text = text.translate(
        str.maketrans({
            "أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا",
            "ى": "ي", "ؤ": "و", "ئ": "ي", "ة": "ه",
        })
    )
    text = NON_WORD.sub(" ", text)
    return SPACES.sub(" ", text).strip()


def apply_palestinian_lexicon(text: str) -> str:
    """Map common Palestinian variants to stable search expressions."""

    normalized = normalize_arabic(text)
    for source in sorted(PALESTINIAN_LEXICON, key=len, reverse=True):
        normalized = re.sub(
            rf"(?<!\w){re.escape(normalize_arabic(source))}(?!\w)",
            normalize_arabic(PALESTINIAN_LEXICON[source]),
            normalized,
        )
    return SPACES.sub(" ", normalized).strip()


def extract_primary_target(query: str) -> str:
    """Extract the intended destination and keep nearby landmarks secondary.

    In Palestinian descriptions, the phrase after ``عند`` or a delivery verb
    normally denotes the destination, while phrases introduced by ``قرب`` or
    ``بجانب`` are supporting landmarks. Preserving this distinction prevents
    a famous nearby landmark from replacing the requested destination.
    """

    patterns = (
        r"(?:عندي|عند|التوصيل\s+(?:ع|على)|توصل\s+(?:ع|على)|روح\s+(?:ع|على)|كمل\s+باتجاه|باتجاه)\s+(.+?)(?=،|,|\s+قرب\s+|\s+مقابل\s+|\s+خلف\s+|\s+في\s+|\s+اطلع\s+|\s+انزل\s+|$)",
        r"(?:الوجهه|الوجهة)\s+(.+?)(?=،|,|\s+قرب\s+|$)",
    )

    for pattern in patterns:
        match = re.search(pattern, query)
        if match:
            target = match.group(1).strip()
            if len(target) >= 3:
                return target

    return query


def strip_locality_suffix(target: str, locality: pd.Series | None) -> str:
    """Remove a trailing Palestinian ``بـ<locality>`` from a target phrase."""

    if locality is None:
        return target

    aliases = {
        normalize_arabic(locality.get("name_ar", "")),
        normalize_arabic(locality.get("name_en", "")),
        normalize_arabic(locality.get("display_name", "")),
    }
    aliases.discard("")
    cleaned = target
    for alias in sorted(aliases, key=len, reverse=True):
        cleaned = re.sub(
            rf"\s+(?:ب|في\s+){re.escape(alias)}$",
            "",
            cleaned,
        ).strip()
    return cleaned or target


def extract_last_mile_detail(query: str) -> str:
    """Keep navigation/building details for the courier, not POI retrieval."""

    match = LAST_MILE_PATTERN.search(query)
    return match.group(0).strip() if match else ""


SPATIAL_RELATIONS: Final[dict[str, tuple[str, ...]]] = {
    "near": ("قرب", "جنب", "بجنب", "حد", "مقابل", "قبال"),
    "at": ("عند", "عندي", "روح على", "توصل ع", "التوصيل على"),
    "after": ("بعد", "ورا", "خلف", "بعد ما تتعدى"),
    "before": ("قبل", "قبل ما توصل"),
    "right": ("عاليمين", "ع اليمين", "يمينك", "اول يمين"),
    "left": ("عاليسار", "ع اليسار", "يسارك", "اول يسار"),
    "up": ("اطلع", "بالطلعه", "فوق", "لفوق"),
    "down": ("انزل", "بالنزله", "تحت", "لتحت"),
    "entrance": ("المدخل", "البوابه", "اول بوابه", "الباب"),
}


def extract_spatial_relations(query: str) -> list[str]:
    """Return understood relation labels without pretending they identify GPS."""

    found: list[str] = []
    for relation, aliases in SPATIAL_RELATIONS.items():
        if any(normalize_arabic(alias) in query for alias in aliases):
            found.append(relation)
    return found


def understanding_coverage(
    locality_found: bool,
    detected_type: str | None,
    extracted_target: str,
    relations: list[str],
    last_mile_detail: str,
) -> float:
    """Coverage of parsed address elements; this is not field accuracy."""

    score = 0.0
    score += 0.25 if locality_found else 0.0
    score += 0.20 if detected_type else 0.0
    score += 0.30 if extracted_target and len(extracted_target) >= 3 else 0.0
    score += 0.15 if relations else 0.0
    score += 0.10 if last_mile_detail else 0.0
    return round(min(score, 1.0), 3)


def clarification_payload(
    candidates: list[Candidate],
    detected_type: str | None,
) -> dict[str, object]:
    """Build one short disambiguation question from grounded candidates."""

    place_word = {
        "place_of_worship": "الجامع/مكان العبادة",
        "hospital": "المستشفى",
        "university": "الجامعة أو الكلية",
        "school": "المدرسة",
        "restaurant": "المطعم",
        "supermarket": "المتجر",
    }.get(detected_type or "", "المكان")

    options = [
        {
            "label": candidate.name,
            "poi_id": candidate.poi_id,
            "lat": candidate.lat,
            "lon": candidate.lon,
        }
        for candidate in candidates[:3]
    ]
    if len(options) >= 2:
        names = "، أو ".join(str(option["label"]) for option in options)
        question = f"أي {place_word} تقصد: {names}؟"
    elif options:
        question = f"هل تقصد {options[0]['label']}؟"
    else:
        question = "ثبّت موقعك مرة واحدة لنحفظه للطلبات القادمة."

    return {"question": question, "options": options}


def haversine_m(lat1: float, lon1: float, lat2: np.ndarray, lon2: np.ndarray) -> np.ndarray:
    """Vectorized great-circle distance in meters."""

    p1, p2 = np.radians(lat1), np.radians(lat2)
    dlat = p2 - p1
    dlon = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_KM * 1_000 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


class AddressEngine:
    """Grounded multilingual POI retriever with an uncertainty-aware decision."""

    REQUIRED_COLUMNS = {
        "poi_id", "display_name", "name_ar", "name_en", "poi_type", "lat", "lon"
    }

    def __init__(self, pois_path: Path | str = DEFAULT_POIS_PATH) -> None:
        self.pois_path = Path(pois_path)
        self.pois = pd.read_csv(self.pois_path, encoding="utf-8-sig")
        missing = self.REQUIRED_COLUMNS - set(self.pois.columns)
        if missing:
            raise ValueError(f"Missing POI columns: {sorted(missing)}")

        self.pois = self.pois.dropna(subset=["poi_id", "lat", "lon"]).copy()
        self.pois["poi_id"] = self.pois["poi_id"].astype("int64")
        self.pois["search_name_ar"] = self.pois["name_ar"].map(normalize_arabic)
        self.pois["search_name_en"] = self.pois["name_en"].map(normalize_arabic)
        self.pois["search_display"] = self.pois["display_name"].map(normalize_arabic)
        self.pois["search_document"] = self.pois.apply(self._build_document, axis=1)

        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 5),
            min_df=1,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )
        self.poi_matrix = self.vectorizer.fit_transform(self.pois["search_document"])
        self.localities = self.pois[self.pois["poi_type"].isin(LOCALITY_TYPES)].copy()

    @staticmethod
    def _build_document(row: pd.Series) -> str:
        names = {
            normalize_arabic(row.get("name_ar", "")),
            normalize_arabic(row.get("name_en", "")),
            normalize_arabic(row.get("display_name", "")),
        }
        names.discard("")
        poi_type = normalize_arabic(row.get("poi_type", ""))
        aliases = " ".join(POI_TYPE_ALIASES.get(str(row.get("poi_type", "")), ()))
        return " ".join(sorted(names)) + f" {poi_type} {normalize_arabic(aliases)}"

    @staticmethod
    def _detect_type(query: str) -> str | None:
        for poi_type, aliases in POI_TYPE_ALIASES.items():
            for alias in aliases:
                normalized_alias = normalize_arabic(alias)
                # Match complete words/phrases. A substring check would, for
                # example, mistake "الجامعية" for "جامع".
                if re.search(
                    rf"(?<!\w)(?:ال)?{re.escape(normalized_alias)}(?!\w)",
                    query,
                ):
                    return poi_type
        return None

    def _detect_locality(self, query: str) -> tuple[pd.Series | None, float]:
        if self.localities.empty:
            return None, 0.0

        best_row: pd.Series | None = None
        best_score = 0.0
        for _, row in self.localities.iterrows():
            names = [row["search_name_ar"], row["search_name_en"], row["search_display"]]
            score = max((partial_ratio(name, query) / 100 for name in names if name), default=0.0)
            # Exact token/phrase presence is much stronger than a fuzzy overlap.
            if any(name and name in query for name in names):
                score = max(score, 0.98)
            if score > best_score:
                best_row, best_score = row, score

        if best_score < MIN_LOCALITY_SCORE:
            return None, best_score
        return best_row, best_score

    def resolve(self, address: str, top_k: int = RESULT_LIMIT) -> dict[str, object]:
        """Resolve an address into grounded POI candidates and a safe action."""

        query = apply_palestinian_lexicon(address)
        if len(query) < 3:
            return {
                "status": "request_pin",
                "confidence": 0.0,
                "understanding_coverage": 0.0,
                "normalized_address": query,
                "detected_locality": None,
                "candidates": [],
                "explanation": ["العنوان قصير جدًا ولا يحتوي أدلة كافية."],
            }

        locality, locality_match = self._detect_locality(query)
        primary_target = strip_locality_suffix(
            extract_primary_target(query),
            locality,
        )
        last_mile_detail = extract_last_mile_detail(query)
        spatial_relations = extract_spatial_relations(query)
        if last_mile_detail and primary_target.endswith(last_mile_detail):
            core_target = primary_target[: -len(last_mile_detail)].strip(" ،,")
            if len(core_target) >= 3:
                primary_target = core_target
        query_vector = self.vectorizer.transform([primary_target])
        similarities = (self.poi_matrix @ query_vector.T).toarray().ravel()
        limit = min(RETRIEVAL_LIMIT, len(similarities))
        candidate_positions = np.argpartition(similarities, -limit)[-limit:]

        detected_type = self._detect_type(primary_target)
        ranked: list[Candidate] = []

        for position in candidate_positions:
            row = self.pois.iloc[int(position)]
            aliases = [row["search_name_ar"], row["search_name_en"], row["search_display"]]
            fuzzy = max(
                (max(partial_ratio(alias, primary_target), token_set_ratio(alias, primary_target)) / 100 for alias in aliases if alias),
                default=0.0,
            )

            distance: int | None = None
            locality_score = 0.0
            if locality is not None:
                distance_value = float(haversine_m(
                    float(locality["lat"]), float(locality["lon"]),
                    np.array([float(row["lat"])]), np.array([float(row["lon"])])
                )[0])
                distance = round(distance_value)
                # Soft geographic prior: strong inside 2 km, fades by 15 km.
                locality_score = float(np.exp(-distance_value / 6_000.0)) * locality_match

            compatible_types = TYPE_COMPATIBILITY.get(
                detected_type or "",
                {detected_type} if detected_type else set(),
            )
            type_score = (
                1.0
                if detected_type and str(row["poi_type"]) in compatible_types
                else 0.0
            )
            text_score = float(similarities[int(position)])
            score = 0.45 * text_score + 0.30 * fuzzy + 0.20 * locality_score + 0.05 * type_score

            display = str(row["name_ar"]) if pd.notna(row["name_ar"]) else str(row["display_name"])
            ranked.append(Candidate(
                poi_id=int(row["poi_id"]), name=display, poi_type=str(row["poi_type"]),
                lat=float(row["lat"]), lon=float(row["lon"]), score=round(score, 4),
                text_score=round(text_score, 4), fuzzy_score=round(fuzzy, 4),
                locality_score=round(locality_score, 4), type_score=round(type_score, 4),
                distance_to_locality_m=distance,
            ))

        ranked.sort(key=lambda item: item.score, reverse=True)

        # OSM may contain two nodes for the same named facility only a few
        # meters apart. Collapse them so users never see duplicate choices.
        deduplicated: list[Candidate] = []
        for candidate in ranked:
            is_duplicate = False
            candidate_name = normalize_arabic(candidate.name)

            for accepted in deduplicated:
                if candidate_name != normalize_arabic(accepted.name):
                    continue

                separation = float(haversine_m(
                    accepted.lat,
                    accepted.lon,
                    np.array([candidate.lat]),
                    np.array([candidate.lon]),
                )[0])

                if separation <= 30.0:
                    is_duplicate = True
                    break

            if not is_duplicate:
                deduplicated.append(candidate)

            if len(deduplicated) >= max(10, top_k):
                break

        winners = deduplicated[:max(1, top_k)]
        top_score = winners[0].score
        second_score = winners[1].score if len(winners) > 1 else 0.0
        margin = max(0.0, top_score - second_score)
        evidence_bonus = 0.04 if locality is not None else 0.0
        evidence_bonus += 0.03 if detected_type is not None else 0.0
        confidence = float(np.clip(0.82 * top_score + 0.70 * margin + evidence_bonus, 0, 1))

        top_type_compatible = True
        if detected_type:
            accepted_types = TYPE_COMPATIBILITY.get(detected_type, {detected_type})
            top_type_compatible = winners[0].poi_type in accepted_types
            if not top_type_compatible:
                # A name match with the wrong category (e.g. Iskan Al-Ghadeer
                # resolving to Al-Ghadeer Supermarket) must never look certain.
                confidence = min(confidence, 0.54)

        detail_needs_confirmation = bool(
            last_mile_detail
            and normalize_arabic(last_mile_detail)
            not in normalize_arabic(winners[0].name)
        )
        if detail_needs_confirmation:
            confidence = min(confidence, 0.70)

        confidence = round(confidence, 3)
        parsed_coverage = understanding_coverage(
            locality_found=locality is not None,
            detected_type=detected_type,
            extracted_target=primary_target,
            relations=spatial_relations,
            last_mile_detail=last_mile_detail,
        )

        if not top_type_compatible:
            status = "request_pin"
        elif detail_needs_confirmation:
            status = "show_top_3"
        elif confidence >= HIGH_CONFIDENCE and margin >= 0.06:
            status = "resolve"
        elif confidence >= MEDIUM_CONFIDENCE:
            status = "show_top_3"
        else:
            status = "request_pin"

        explanation = [f"تمت مقارنة العنوان مع {len(self.pois):,} معلم حقيقي محليًا."]
        if locality is not None:
            locality_name = locality["name_ar"] if pd.notna(locality["name_ar"]) else locality["display_name"]
            explanation.append(f"تم التعرف على المنطقة المحتملة: {locality_name}.")
        else:
            locality_name = None
            explanation.append("لم تُحدّد المنطقة بثقة؛ لذلك خُفّضت الثقة.")
        if detected_type:
            explanation.append(f"تم التعرف على نوع المكان: {detected_type}.")
        if not top_type_compatible:
            explanation.append(
                "الاسم الأقرب موجود، لكن نوعه لا يطابق نوع الوجهة؛ طُلب Pin لمنع إرسال المندوب إلى معلم خاطئ."
            )
        if detail_needs_confirmation:
            explanation.append(
                "تم فهم الوجهة العامة، لكن تفاصيل المدخل/المبنى غير موثقة كنقطة مستقلة وتحتاج تأكيدًا مرة واحدة."
            )
        if status == "request_pin":
            explanation.append("الأدلة غير كافية؛ طلب الموقع أكثر أمانًا من التخمين.")
        elif status == "show_top_3":
            explanation.append("النتائج متقاربة؛ يجب أن يختار المستخدم من أفضل ثلاثة.")
        else:
            explanation.append("أفضل نتيجة متقدمة بوضوح على البدائل.")

        clarification = None
        if status != "resolve":
            clarification = clarification_payload(winners, detected_type)

        return {
            "status": status,
            "confidence": confidence,
            "understanding_coverage": parsed_coverage,
            "score_margin": round(margin, 4),
            "normalized_address": query,
            "extracted_target": primary_target,
            "last_mile_detail": last_mile_detail or None,
            "spatial_relations": spatial_relations,
            "detail_needs_confirmation": detail_needs_confirmation,
            "detected_locality": locality_name,
            "detected_type": detected_type,
            "candidates": [asdict(candidate) for candidate in winners],
            "clarification": clarification,
            "explanation": explanation,
            "model": "char_tfidf+rapidfuzz+spatial_reranking+uncertainty_gate",
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Resolve a Palestinian descriptive address.")
    parser.add_argument("address", help="Descriptive Arabic or mixed-language address")
    parser.add_argument("--pois", type=Path, default=DEFAULT_POIS_PATH)
    args = parser.parse_args()
    engine = AddressEngine(args.pois)
    print(json.dumps(engine.resolve(args.address), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
