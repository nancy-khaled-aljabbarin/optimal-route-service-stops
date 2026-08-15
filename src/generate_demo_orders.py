"""Generate spatially grounded Palestinian synthetic address cases."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Final

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

PROJECT_DIR: Final[Path] = Path(__file__).resolve().parent.parent

POIS_INPUT: Final[Path] = (
    PROJECT_DIR / "data" / "processed" / "pois_clean.csv"
)

OUTPUT_PATH: Final[Path] = (
    PROJECT_DIR
    / "data"
    / "demo"
    / "synthetic_address_cases.csv"
)

RANDOM_SEED: Final[int] = 42
TARGET_COUNT: Final[int] = 200
VARIANTS_PER_TARGET: Final[int] = 4

EARTH_RADIUS_KM: Final[float] = 6_371.0088
MAX_NEAR_DISTANCE_METERS: Final[int] = 300
MIN_CONFLICT_DISTANCE_METERS: Final[int] = 10_000

ARABIC_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"[\u0600-\u06FF]"
)

LATIN_PATTERN: Final[re.Pattern[str]] = re.compile(
    r"[A-Za-z]"
)

DELIVERY_RELEVANT_TYPES: Final[list[str]] = [
    "supermarket",
    "pharmacy",
    "hospital",
    "school",
    "university",
    "restaurant",
    "cafe",
    "bakery",
    "bank",
    "fuel",
    "community_centre",
    "place_of_worship",
    "public_building",
]

LOCALITY_TYPES: Final[set[str]] = {
    "city",
    "town",
    "village",
    "hamlet",
    "neighbourhood",
    "suburb",
}

CASE_COUNTS: Final[dict[str, int]] = {
    "direct": 160,
    "palestinian_dialect": 160,
    "spelling_error": 120,
    "multi_landmark": 120,
    "reordered": 80,
    "incomplete": 80,
    "alias_or_mixed_language": 40,
    "conflicting_locality": 40,
}

EXPECTED_ACTIONS: Final[dict[str, str]] = {
    "direct": "resolve",
    "palestinian_dialect": "resolve",
    "spelling_error": "show_top_3",
    "multi_landmark": "resolve",
    "reordered": "show_top_3",
    "incomplete": "request_pin",
    "alias_or_mixed_language": "show_top_3",
    "conflicting_locality": "request_clarification",
}

NON_TRAINING_CASES: Final[set[str]] = {
    "incomplete",
    "conflicting_locality",
}

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Validation and distance helpers
# ---------------------------------------------------------------------------

def validate_configuration() -> None:
    """Validate dataset configuration and required inputs."""

    expected_total = TARGET_COUNT * VARIANTS_PER_TARGET
    configured_total = sum(CASE_COUNTS.values())

    if configured_total != expected_total:
        raise ValueError(
            f"Configured cases equal {configured_total}; "
            f"{expected_total} are required."
        )

    if any(count > TARGET_COUNT for count in CASE_COUNTS.values()):
        raise ValueError(
            "A case count cannot exceed the number of destinations "
            "because each destination receives unique case types."
        )

    if not POIS_INPUT.exists():
        raise FileNotFoundError(
            f"Clean POI file was not found: {POIS_INPUT}\n"
            "Run src/prepare_data.py first."
        )


def clean_text(value: object) -> str:
    """Convert a value into clean text without pandas null markers."""

    if pd.isna(value):
        return ""

    return str(value).strip()


def contains_arabic(value: object) -> bool:
    """Return True only when a value contains actual Arabic letters."""

    return bool(ARABIC_PATTERN.search(clean_text(value)))


def contains_latin(value: object) -> bool:
    """Return True when a value contains at least one Latin letter."""

    return bool(LATIN_PATTERN.search(clean_text(value)))


def arabic_name(row: pd.Series) -> str:
    """Return the verified Arabic canonical name of a POI."""

    value = clean_text(row.get("name_ar", ""))

    if not contains_arabic(value):
        raise ValueError(
            f"POI {row.get('poi_id', 'unknown')} has no valid Arabic name."
        )

    return value


def haversine_distances(
    latitude: float,
    longitude: float,
    candidates: pd.DataFrame,
) -> np.ndarray:
    """Calculate distances from one point to many points in meters."""

    lat1 = np.radians(latitude)
    lon1 = np.radians(longitude)

    lat2 = np.radians(
        candidates["lat"].to_numpy(
            dtype=float,
            copy=True,
        )
    )

    lon2 = np.radians(
        candidates["lon"].to_numpy(
            dtype=float,
            copy=True,
        )
    )

    delta_lat = lat2 - lat1
    delta_lon = lon2 - lon1

    haversine = (
        np.sin(delta_lat / 2.0) ** 2
        + np.cos(lat1)
        * np.cos(lat2)
        * np.sin(delta_lon / 2.0) ** 2
    )

    central_angle = 2.0 * np.arcsin(
        np.sqrt(np.clip(haversine, 0.0, 1.0))
    )

    return central_angle * EARTH_RADIUS_KM * 1_000.0


def find_nearest_rows(
    target: pd.Series,
    candidates: pd.DataFrame,
    count: int,
) -> list[tuple[pd.Series, float]]:
    """Return nearest candidates while excluding the target itself."""

    filtered = candidates[
        candidates["poi_id"] != target["poi_id"]
    ].copy()

    if filtered.empty:
        return []

    distances = haversine_distances(
        latitude=float(target["lat"]),
        longitude=float(target["lon"]),
        candidates=filtered,
    )

    nearest_positions = np.argsort(distances)[:count]

    return [
        (
            filtered.iloc[int(position)],
            float(distances[int(position)]),
        )
        for position in nearest_positions
    ]


def find_nearby_landmarks(
    target: pd.Series,
    landmarks: pd.DataFrame,
) -> list[tuple[pd.Series, float]]:
    """Return up to two landmarks within the allowed near distance."""

    nearest = find_nearest_rows(
        target=target,
        candidates=landmarks,
        count=10,
    )

    valid_landmarks: list[tuple[pd.Series, float]] = []
    used_names: set[str] = set()

    target_name = arabic_name(target).casefold()

    for landmark, distance in nearest:
        landmark_name = arabic_name(landmark)

        normalized_name = landmark_name.casefold()

        if not landmark_name:
            continue

        if normalized_name == target_name:
            continue

        if normalized_name in used_names:
            continue

        if distance > MAX_NEAR_DISTANCE_METERS:
            continue

        valid_landmarks.append(
            (landmark, distance)
        )

        used_names.add(normalized_name)

        if len(valid_landmarks) == 2:
            break

    return valid_landmarks


def find_conflicting_locality(
    target: pd.Series,
    localities: pd.DataFrame,
) -> tuple[pd.Series, float]:
    """Return a distant locality for contradiction-detection cases."""

    distances = haversine_distances(
        latitude=float(target["lat"]),
        longitude=float(target["lon"]),
        candidates=localities,
    )

    valid_positions = np.where(
        distances >= MIN_CONFLICT_DISTANCE_METERS
    )[0]

    if len(valid_positions) == 0:
        raise ValueError(
            "No locality is distant enough to create a valid conflict."
        )

    farthest_position = int(
        valid_positions[
            np.argmax(distances[valid_positions])
        ]
    )

    return (
        localities.iloc[farthest_position],
        float(distances[farthest_position]),
    )


# ---------------------------------------------------------------------------
# Target selection and split strategy
# ---------------------------------------------------------------------------

def select_targets(
    pois: pd.DataFrame,
    landmarks: pd.DataFrame,
    random_generator: np.random.Generator,
) -> tuple[
    pd.DataFrame,
    dict[int, list[tuple[pd.Series, float]]],
]:
    """Select diverse destinations with two valid nearby landmarks."""

    candidates = pois[
        pois["poi_type"].isin(DELIVERY_RELEVANT_TYPES)
        & pois["name_ar"].apply(contains_arabic)
    ].copy()

    candidates["name_ar"] = (
        candidates["name_ar"]
        .astype(str)
        .str.strip()
    )

    candidates = candidates[
        candidates["name_ar"].str.len() >= 3
    ]

    # Keep one destination per name to avoid contradictory labels.
    candidates = candidates.drop_duplicates(
        subset=["name_ar"],
        keep="first",
    )

    candidates = candidates.drop_duplicates(
        subset=["name_ar", "lat", "lon"],
        keep="first",
    )

    grouped_indices: dict[str, list[int]] = {}

    for poi_type in DELIVERY_RELEVANT_TYPES:
        group_indices = candidates.index[
            candidates["poi_type"] == poi_type
        ].to_numpy(copy=True)

        random_generator.shuffle(group_indices)

        grouped_indices[poi_type] = (
            group_indices.tolist()
        )

    selected_indices: list[int] = []

    landmark_context: dict[
        int,
        list[tuple[pd.Series, float]],
    ] = {}

    while len(selected_indices) < TARGET_COUNT:
        added_in_round = False

        for poi_type in DELIVERY_RELEVANT_TYPES:
            available = grouped_indices[poi_type]

            while available:
                candidate_index = available.pop()
                target = candidates.loc[candidate_index]

                nearby_landmarks = find_nearby_landmarks(
                    target=target,
                    landmarks=landmarks,
                )

                # Two grounded landmarks are required for robust cases.
                if len(nearby_landmarks) < 2:
                    continue

                target_id = int(target["poi_id"])

                selected_indices.append(candidate_index)
                landmark_context[target_id] = nearby_landmarks
                added_in_round = True

                break

            if len(selected_indices) == TARGET_COUNT:
                break

        if not added_in_round:
            break

    if len(selected_indices) < TARGET_COUNT:
        raise ValueError(
            f"Only {len(selected_indices)} destinations have "
            f"two landmarks within {MAX_NEAR_DISTANCE_METERS} meters. "
            f"{TARGET_COUNT} are required."
        )

    selected = candidates.loc[
        selected_indices
    ].reset_index(drop=True)

    return selected, landmark_context


def assign_target_splits(
    targets: pd.DataFrame,
    random_generator: np.random.Generator,
) -> dict[int, str]:
    """Split by destination ID to prevent location leakage."""

    target_ids = (
        targets["poi_id"]
        .astype(int)
        .to_numpy(copy=True)
    )

    random_generator.shuffle(target_ids)

    split_map: dict[int, str] = {}

    split_map.update(
        {
            int(poi_id): "train"
            for poi_id in target_ids[:140]
        }
    )

    split_map.update(
        {
            int(poi_id): "validation"
            for poi_id in target_ids[140:170]
        }
    )

    split_map.update(
        {
            int(poi_id): "test"
            for poi_id in target_ids[170:200]
        }
    )

    return split_map


def create_case_plan(
    random_generator: np.random.Generator,
) -> list[list[str]]:
    """Assign four unique case types to each destination."""

    remaining = CASE_COUNTS.copy()
    plan: list[list[str]] = []

    for _ in range(TARGET_COUNT):
        available = [
            case_type
            for case_type, count in remaining.items()
            if count > 0
        ]

        random_generator.shuffle(available)

        available.sort(
            key=lambda case_type: remaining[case_type],
            reverse=True,
        )

        selected_cases = available[
            :VARIANTS_PER_TARGET
        ]

        if len(selected_cases) < VARIANTS_PER_TARGET:
            raise ValueError(
                "Could not assign four unique cases "
                "to every destination."
            )

        for case_type in selected_cases:
            remaining[case_type] -= 1

        plan.append(selected_cases)

    if any(count != 0 for count in remaining.values()):
        raise ValueError(
            f"Case allocation is incomplete: {remaining}"
        )

    return plan


# ---------------------------------------------------------------------------
# Address generation
# ---------------------------------------------------------------------------

def introduce_spelling_noise(text: str) -> str:
    """Introduce deterministic informal Arabic spelling variation."""

    noisy = text

    replacements = [
        ("أ", "ا"),
        ("إ", "ا"),
        ("آ", "ا"),
        ("ة", "ه"),
        ("ى", "ي"),
        ("ؤ", "و"),
        ("ئ", "ي"),
    ]

    for original, replacement in replacements:
        noisy = noisy.replace(
            original,
            replacement,
        )

    if noisy == text and len(noisy) >= 6:
        middle = len(noisy) // 2
        noisy = (
            noisy[:middle]
            + noisy[middle + 1:]
        )

    return noisy


def create_alias(
    target_name: str,
    english_name: str,
) -> str:
    """Return an available English alias or a shortened local name."""

    cleaned_english = clean_text(english_name)

    if (
        contains_latin(cleaned_english)
        and cleaned_english.casefold()
        != target_name.casefold()
    ):
        return cleaned_english

    words = target_name.split()

    if len(words) > 1:
        return " ".join(words[-2:])

    return target_name


def build_address_text(
    case_type: str,
    target_name: str,
    target_type: str,
    locality_name: str,
    landmark_names: list[str],
    alias_name: str,
    conflicting_locality: str,
    template_index: int,
) -> str:
    """Build a grounded Palestinian address case."""

    first_landmark = landmark_names[0]
    second_landmark = landmark_names[1]

    if case_type == "direct":
        return f"{locality_name}، عند {target_name}"

    if case_type == "palestinian_dialect":
        templates = [
            f"بـ{locality_name}، بدك توصل عـ {target_name}",
            f"{locality_name}، عند {target_name} بالزبط",
            f"التوصيل على {target_name} بـ{locality_name}",
            f"بـ{locality_name}، روح على {target_name}",
        ]

        return templates[template_index % len(templates)]

    if case_type == "spelling_error":
        return (
            f"{introduce_spelling_noise(locality_name)}، "
            f"عند {introduce_spelling_noise(target_name)}"
        )

    if case_type == "multi_landmark":
        return (
            f"{locality_name}، عند {target_name}، "
            f"قريب من {first_landmark} و{second_landmark}"
        )

    if case_type == "reordered":
        return f"عند {target_name}، بـ{locality_name}"

    if case_type == "incomplete":
        generic_type = {
            "supermarket": "السوبرماركت",
            "pharmacy": "الصيدلية",
            "hospital": "المستشفى",
            "school": "المدرسة",
            "university": "الجامعة",
            "restaurant": "المطعم",
            "cafe": "الكافيه",
            "bakery": "المخبز",
            "bank": "البنك",
            "fuel": "محطة المحروقات",
            "community_centre": "المركز",
            "place_of_worship": "المسجد أو الكنيسة",
            "public_building": "المبنى العام",
        }.get(target_type, "المكان")

        return f"{locality_name}، عند {generic_type}"

    if case_type == "alias_or_mixed_language":
        return (
            f"{locality_name}، {alias_name}، "
            f"قريب من {first_landmark}"
        )

    if case_type == "conflicting_locality":
        return (
            f"{conflicting_locality}، عند {target_name}، "
            f"قريب من {first_landmark}"
        )

    raise ValueError(
        f"Unsupported address case: {case_type}"
    )


# ---------------------------------------------------------------------------
# Dataset generation
# ---------------------------------------------------------------------------

def generate_records(
    pois: pd.DataFrame,
    targets: pd.DataFrame,
    landmark_context: dict[
        int,
        list[tuple[pd.Series, float]],
    ],
    split_map: dict[int, str],
    case_plan: list[list[str]],
) -> pd.DataFrame:
    """Generate grounded records and their expected system actions."""

    localities = pois[
        pois["poi_type"].isin(LOCALITY_TYPES)
        & pois["name_ar"].apply(contains_arabic)
    ].copy()
    if localities.empty:
        raise ValueError(
            "No locality records are available."
        )

    records: list[dict[str, object]] = []

    for target_position, (_, target) in enumerate(
        targets.iterrows()
    ):
        target_id = int(target["poi_id"])

        nearest_localities = find_nearest_rows(
            target=target,
            candidates=localities,
            count=1,
        )

        if not nearest_localities:
            raise ValueError(
                f"No locality was found for POI {target_id}."
            )

        locality, locality_distance = (
            nearest_localities[0]
        )

        conflicting_locality, conflict_distance = (
            find_conflicting_locality(
                target=target,
                localities=localities,
            )
        )

        nearby_landmarks = landmark_context[
            target_id
        ]

        landmark_rows = [
            row
            for row, _ in nearby_landmarks
        ]

        landmark_distances = [
            round(distance)
            for _, distance in nearby_landmarks
        ]

        landmark_names = [
            arabic_name(row)
            for row in landmark_rows
        ]

        landmark_ids = [
            int(row["poi_id"])
            for row in landmark_rows
        ]

        target_name = arabic_name(target)

        locality_name = arabic_name(locality)

        alias_name = create_alias(
            target_name=target_name,
            english_name=clean_text(target["name_en"]),
        )

        for variant_position, case_type in enumerate(
            case_plan[target_position]
        ):
            address_text = build_address_text(
                case_type=case_type,
                target_name=target_name,
                target_type=clean_text(
                    target["poi_type"]
                ),
                locality_name=locality_name,
                landmark_names=landmark_names,
                alias_name=alias_name,
                conflicting_locality=clean_text(
                    conflicting_locality[
                        "name_ar"
                    ]
                ),
                template_index=(
                    target_position
                    + variant_position
                ),
            )

            eligible_for_training = (
                case_type not in NON_TRAINING_CASES
            )

            records.append(
                {
                    "address_id": (
                        f"SYN-{len(records) + 1:04d}"
                    ),
                    "address_text": address_text,
                    "address_case": case_type,
                    "target_poi_id": target_id,
                    "target_name": target_name,
                    "target_type": target["poi_type"],
                    "target_lat": float(target["lat"]),
                    "target_lon": float(target["lon"]),
                    "locality_poi_id": int(
                        locality["poi_id"]
                    ),
                    "locality_name": locality_name,
                    "locality_distance_m": round(
                        locality_distance
                    ),
                    "landmark_1_id": landmark_ids[0],
                    "landmark_1_name": landmark_names[0],
                    "landmark_1_distance_m": (
                        landmark_distances[0]
                    ),
                    "landmark_2_id": landmark_ids[1],
                    "landmark_2_name": landmark_names[1],
                    "landmark_2_distance_m": (
                        landmark_distances[1]
                    ),
                    "conflict_distance_m": (
                        round(conflict_distance)
                        if case_type
                        == "conflicting_locality"
                        else pd.NA
                    ),
                    "expected_action": (
                        EXPECTED_ACTIONS[case_type]
                    ),
                    "is_resolvable": (
                        eligible_for_training
                    ),
                    "eligible_for_training": (
                        eligible_for_training
                    ),
                    "split": split_map[target_id],
                    "ground_truth_source": (
                        "OpenStreetMap_POI"
                    ),
                    "data_source": "synthetic_demo",
                    "is_synthetic": True,
                }
            )

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Quality gate
# ---------------------------------------------------------------------------

def validate_output(
    dataframe: pd.DataFrame,
    pois: pd.DataFrame,
) -> None:
    """Reject inconsistent, duplicated, or spatially invalid output."""

    expected_total = (
        TARGET_COUNT * VARIANTS_PER_TARGET
    )

    if len(dataframe) != expected_total:
        raise ValueError(
            f"Expected {expected_total} rows; "
            f"generated {len(dataframe)}."
        )

    actual_counts = (
        dataframe["address_case"]
        .value_counts()
        .to_dict()
    )

    if actual_counts != CASE_COUNTS:
        raise ValueError(
            "Incorrect case distribution.\n"
            f"Expected: {CASE_COUNTS}\n"
            f"Actual: {actual_counts}"
        )

    # Duplicate resolvable addresses could create contradictory
    # training labels, so they are not allowed.
    training_rows = dataframe[
        dataframe["eligible_for_training"]
    ].copy()

    duplicated_training_text = training_rows[
        "address_text"
    ].duplicated(
        keep=False
    )

    if duplicated_training_text.any():
        duplicate_examples = (
            training_rows.loc[
                duplicated_training_text,
                [
                    "address_text",
                    "target_poi_id",
                    "address_case",
                ],
            ]
            .sort_values("address_text")
        )

        raise ValueError(
            "Duplicate address texts were found in "
            "training-eligible records:\n"
            f"{duplicate_examples.head(10)}"
        )

    # Ambiguous duplicates are acceptable only in guardrail cases,
    # because the expected response is to ask for a pin or clarification.
    guardrail_rows = dataframe[
        ~dataframe["eligible_for_training"]
    ].copy()

    guardrail_duplicate_count = int(
        guardrail_rows[
            "address_text"
        ].duplicated().sum()
    )

    logger.info(
        "Allowed ambiguous guardrail duplicates: %s",
        guardrail_duplicate_count,
    )

    split_targets = {
        split_name: set(
            dataframe.loc[
                dataframe["split"] == split_name,
                "target_poi_id",
            ]
        )
        for split_name in [
            "train",
            "validation",
            "test",
        ]
    }

    if (
        split_targets["train"]
        & split_targets["validation"]
    ):
        raise ValueError(
            "Target leakage between train and validation."
        )

    if (
        split_targets["train"]
        & split_targets["test"]
    ):
        raise ValueError(
            "Target leakage between train and test."
        )

    if (
        split_targets["validation"]
        & split_targets["test"]
    ):
        raise ValueError(
            "Target leakage between validation and test."
        )

    spatial_cases = dataframe[
        dataframe["address_case"].isin(
            [
                "multi_landmark",
                "conflicting_locality",
            ]
        )
    ]

    invalid_landmarks = spatial_cases[
        (
            spatial_cases[
                "landmark_1_distance_m"
            ] > MAX_NEAR_DISTANCE_METERS
        )
        | (
            (
                spatial_cases["address_case"]
                == "multi_landmark"
            )
            & (
                spatial_cases[
                    "landmark_2_distance_m"
                ] > MAX_NEAR_DISTANCE_METERS
            )
        )
    ]

    if not invalid_landmarks.empty:
        raise ValueError(
            "A spatial description references a landmark "
            "farther than the allowed distance."
        )

    conflict_cases = dataframe[
        dataframe["address_case"]
        == "conflicting_locality"
    ]

    invalid_conflicts = conflict_cases[
        conflict_cases["conflict_distance_m"]
        < MIN_CONFLICT_DISTANCE_METERS
    ]

    if not invalid_conflicts.empty:
        raise ValueError(
            "A conflicting locality is not sufficiently distant."
        )

    # Arabic is the canonical user-facing language. English aliases are
    # allowed only inside the generated address for the mixed-language case.
    for column in [
        "target_name",
        "locality_name",
        "landmark_1_name",
        "landmark_2_name",
    ]:
        invalid_language = ~dataframe[column].apply(contains_arabic)

        if invalid_language.any():
            examples = dataframe.loc[
                invalid_language,
                ["address_id", "address_case", column],
            ].head(10)

            raise ValueError(
                f"Column {column} contains non-Arabic canonical names:\n"
                f"{examples}"
            )

    poi_lookup = pois.set_index("poi_id")

    for _, record in dataframe.iterrows():
        poi_id = int(record["target_poi_id"])

        if poi_id not in poi_lookup.index:
            raise ValueError(
                f"Unknown target POI ID: {poi_id}"
            )

        source_poi = poi_lookup.loc[poi_id]

        coordinates_match = (
            np.isclose(
                float(record["target_lat"]),
                float(source_poi["lat"]),
            )
            and np.isclose(
                float(record["target_lon"]),
                float(source_poi["lon"]),
            )
        )

        if not coordinates_match:
            raise ValueError(
                f"Coordinate mismatch for POI {poi_id}."
            )


# ---------------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------------

def main() -> None:
    """Generate, validate, and save synthetic address cases."""

    validate_configuration()

    random_generator = np.random.default_rng(
        RANDOM_SEED
    )

    pois = pd.read_csv(
        POIS_INPUT,
        encoding="utf-8-sig",
    )

    landmarks = pois[
        pois["poi_type"].isin(
            DELIVERY_RELEVANT_TYPES
        )
        & pois["name_ar"].apply(contains_arabic)
    ].copy()
    targets, landmark_context = select_targets(
        pois=pois,
        landmarks=landmarks,
        random_generator=random_generator,
    )

    split_map = assign_target_splits(
        targets=targets,
        random_generator=random_generator,
    )

    case_plan = create_case_plan(
        random_generator=random_generator,
    )

    dataset = generate_records(
        pois=pois,
        targets=targets,
        landmark_context=landmark_context,
        split_map=split_map,
        case_plan=case_plan,
    )

    validate_output(
        dataframe=dataset,
        pois=pois,
    )

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataset.to_csv(
        OUTPUT_PATH,
        index=False,
        encoding="utf-8-sig",
    )

    logger.info(
        "Synthetic address dataset generated successfully."
    )

    logger.info(
        "Total records: %s",
        f"{len(dataset):,}",
    )

    logger.info(
        "Unique destinations: %s",
        dataset["target_poi_id"].nunique(),
    )

    logger.info(
        "Training-eligible records: %s",
        int(
            dataset[
                "eligible_for_training"
            ].sum()
        ),
    )

    logger.info(
        "Guardrail records: %s",
        int(
            (
                ~dataset[
                    "eligible_for_training"
                ]
            ).sum()
        ),
    )

    logger.info(
        "Split destinations: %s",
        dataset.groupby(
            "split"
        )["target_poi_id"].nunique().to_dict(),
    )

    logger.info(
        "Maximum first-landmark distance: %s m",
        int(
            dataset[
                "landmark_1_distance_m"
            ].max()
        ),
    )

    logger.info(
        "Maximum second-landmark distance: %s m",
        int(
            dataset[
                "landmark_2_distance_m"
            ].max()
        ),
    )

    logger.info(
        "Output: %s",
        OUTPUT_PATH,
    )

    logger.warning(
        "Synthetic data must not be reported "
        "as field-measured accuracy."
    )


if __name__ == "__main__":
    main()