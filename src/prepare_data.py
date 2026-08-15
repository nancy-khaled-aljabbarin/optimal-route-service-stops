"""Prepare and validate geospatial data for the Smart Address AI prototype."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Final

import pandas as pd


# ---------------------------------------------------------------------------
# Project configuration
# ---------------------------------------------------------------------------

PROJECT_DIR: Final[Path] = Path(__file__).resolve().parent.parent
RAW_DIR: Final[Path] = PROJECT_DIR / "data" / "raw"
PROCESSED_DIR: Final[Path] = PROJECT_DIR / "data" / "processed"

POIS_INPUT: Final[Path] = RAW_DIR / "ramallah_albireh_pois.csv"
OBSTACLES_INPUT: Final[Path] = (
    RAW_DIR / "ramallah_albireh_obstacles_osm.csv"
)

POIS_OUTPUT: Final[Path] = PROCESSED_DIR / "pois_clean.csv"
OBSTACLES_OUTPUT: Final[Path] = (
    PROCESSED_DIR / "obstacles_clean.csv"
)

# Bounding box with a small safety margin around the pilot region.
PILOT_BOUNDS: Final[dict[str, float]] = {
    "min_lat": 31.80,
    "max_lat": 32.10,
    "min_lon": 34.95,
    "max_lon": 35.45,
}

POI_TYPE_COLUMNS: Final[list[str]] = [
    "amenity",
    "shop",
    "tourism",
    "office",
    "place",
    "public_transport",
    "highway",
]

RELEVANT_BARRIER_TYPES: Final[set[str]] = {
    "checkpoint",
    "block",
}

RESTRICTED_ACCESS_VALUES: Final[set[str]] = {
    "no",
    "permit",
}

OBSTACLE_KEYWORDS: Final[str] = (
    r"checkpoint|closure|israeli|separation|"
    r"حاجز|اغلاق|إغلاق|بوابة اسرائيلية"
)

# These OSM records were visually cross-referenced with the OCHA
# West Bank Access Restrictions map (December 2025 reference date).
OCHA_CROSS_REFERENCES: Final[dict[int, str]] = {
    518738834: "2025-12",   # Bait El DCO Checkpoint
    2426563024: "2025-12",  # Beitunya Checkpoint
}


logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s | %(message)s",
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Shared validation helpers
# ---------------------------------------------------------------------------

def validate_input_file(path: Path) -> None:
    """Ensure that an expected raw-data file exists."""

    if not path.exists():
        raise FileNotFoundError(
            f"Required input file was not found: {path}"
        )


def validate_columns(
    dataframe: pd.DataFrame,
    required_columns: set[str],
    dataset_name: str,
) -> None:
    """Ensure that the input dataset contains its required schema."""

    missing_columns = required_columns.difference(
        dataframe.columns
    )

    if missing_columns:
        missing = ", ".join(sorted(missing_columns))

        raise ValueError(
            f"{dataset_name} is missing required columns: {missing}"
        )


def clean_text_column(series: pd.Series) -> pd.Series:
    """Normalize empty and whitespace-only text values."""

    cleaned = series.astype("string").str.strip()

    return cleaned.replace(
        {
            "": pd.NA,
            "nan": pd.NA,
            "None": pd.NA,
        }
    )


def prepare_coordinates(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Convert coordinates to numeric values and enforce pilot bounds."""

    prepared = dataframe.copy()

    prepared["@lat"] = pd.to_numeric(
        prepared["@lat"],
        errors="coerce",
    )

    prepared["@lon"] = pd.to_numeric(
        prepared["@lon"],
        errors="coerce",
    )

    prepared = prepared.dropna(
        subset=["@lat", "@lon"]
    )

    inside_pilot_region = (
        prepared["@lat"].between(
            PILOT_BOUNDS["min_lat"],
            PILOT_BOUNDS["max_lat"],
        )
        & prepared["@lon"].between(
            PILOT_BOUNDS["min_lon"],
            PILOT_BOUNDS["max_lon"],
        )
    )

    return prepared.loc[inside_pilot_region].copy()


def read_csv(path: Path) -> pd.DataFrame:
    """Read a UTF-8 CSV file while preserving the raw source."""

    validate_input_file(path)

    return pd.read_csv(
        path,
        encoding="utf-8-sig",
    )


# ---------------------------------------------------------------------------
# POI preparation
# ---------------------------------------------------------------------------

def prepare_pois() -> pd.DataFrame:
    """Clean and standardize points of interest for address resolution."""

    raw = read_csv(POIS_INPUT)

    validate_columns(
        dataframe=raw,
        required_columns={
            "@id",
            "name",
            "name:ar",
            "@lat",
            "@lon",
        },
        dataset_name="POI dataset",
    )

    dataframe = prepare_coordinates(raw)

    dataframe["@id"] = pd.to_numeric(
        dataframe["@id"],
        errors="coerce",
    ).astype("Int64")

    dataframe["name"] = clean_text_column(
        dataframe["name"]
    )

    dataframe["name:ar"] = clean_text_column(
        dataframe["name:ar"]
    )

    if "name:en" in dataframe.columns:
        dataframe["name:en"] = clean_text_column(
            dataframe["name:en"]
        )
    else:
        dataframe["name:en"] = dataframe["name"]

    dataframe = dataframe.dropna(
        subset=["@id"]
    )

    has_valid_name = (
        dataframe["name"].notna()
        | dataframe["name:ar"].notna()
        | dataframe["name:en"].notna()
    )

    dataframe = dataframe.loc[
        has_valid_name
    ].copy()

    # Arabic is preferred for the UI, followed by English/general names.
    dataframe["display_name"] = (
        dataframe["name:ar"]
        .fillna(dataframe["name:en"])
        .fillna(dataframe["name"])
    )

    existing_type_columns = [
        column
        for column in POI_TYPE_COLUMNS
        if column in dataframe.columns
    ]

    if existing_type_columns:
        dataframe["poi_type"] = (
            dataframe[existing_type_columns]
            .bfill(axis=1)
            .iloc[:, 0]
            .fillna("other")
        )
    else:
        dataframe["poi_type"] = "other"

    dataframe = dataframe.rename(
        columns={
            "@id": "poi_id",
            "name:ar": "name_ar",
            "name:en": "name_en",
            "@lat": "lat",
            "@lon": "lon",
        }
    )

    prepared = dataframe[
        [
            "poi_id",
            "display_name",
            "name_ar",
            "name_en",
            "poi_type",
            "lat",
            "lon",
        ]
    ].copy()

    prepared = prepared.drop_duplicates(
        subset=["poi_id"],
        keep="first",
    )

    prepared = prepared.drop_duplicates(
        subset=[
            "display_name",
            "lat",
            "lon",
        ],
        keep="first",
    )

    prepared = prepared.sort_values(
        by=["poi_type", "display_name"],
        na_position="last",
    ).reset_index(drop=True)

    if prepared.empty:
        raise ValueError(
            "POI preparation produced an empty dataset."
        )

    return prepared


# ---------------------------------------------------------------------------
# Obstacle preparation
# ---------------------------------------------------------------------------

def prepare_obstacles() -> pd.DataFrame:
    """Select road-relevant obstacle candidates without assuming live status."""

    raw = read_csv(OBSTACLES_INPUT)

    validate_columns(
        dataframe=raw,
        required_columns={
            "@id",
            "name",
            "name:ar",
            "barrier",
            "access",
            "@lat",
            "@lon",
        },
        dataset_name="Obstacle dataset",
    )

    dataframe = prepare_coordinates(raw)

    dataframe["@id"] = pd.to_numeric(
        dataframe["@id"],
        errors="coerce",
    ).astype("Int64")

    dataframe["name"] = clean_text_column(
        dataframe["name"]
    )

    dataframe["name:ar"] = clean_text_column(
        dataframe["name:ar"]
    )

    dataframe["barrier"] = clean_text_column(
        dataframe["barrier"]
    )

    dataframe["access"] = clean_text_column(
        dataframe["access"]
    )

    dataframe = dataframe.dropna(
        subset=["@id"]
    )

    combined_names = (
        dataframe["name"].fillna("")
        + " "
        + dataframe["name:ar"].fillna("")
    ).str.lower()

    name_signal = combined_names.str.contains(
        OBSTACLE_KEYWORDS,
        regex=True,
        na=False,
    )

    type_signal = dataframe["barrier"].isin(
        RELEVANT_BARRIER_TYPES
    )

    access_signal = dataframe["access"].isin(
        RESTRICTED_ACCESS_VALUES
    )

    selected = dataframe.loc[
        name_signal | type_signal | access_signal
    ].copy()

    selected["selection_reason"] = ""

    selected.loc[
        name_signal.loc[selected.index],
        "selection_reason",
    ] += "name_signal|"

    selected.loc[
        type_signal.loc[selected.index],
        "selection_reason",
    ] += "barrier_type|"

    selected.loc[
        access_signal.loc[selected.index],
        "selection_reason",
    ] += "restricted_access|"

    selected["selection_reason"] = (
        selected["selection_reason"]
        .str.rstrip("|")
    )

    selected["display_name"] = (
        selected["name:ar"]
        .fillna(selected["name"])
        .fillna(
            "OSM obstacle "
            + selected["@id"].astype(str)
        )
    )

    # Static sources confirm a candidate's existence, not its live status.
    selected["source"] = "OpenStreetMap"
    selected["reference_date"] = pd.NA
    selected["current_status"] = "unknown"
    selected["verification_status"] = "needs_review"

    for osm_id, reference_date in OCHA_CROSS_REFERENCES.items():
        reviewed = selected["@id"].eq(osm_id)

        selected.loc[
            reviewed,
            "source",
        ] = "OpenStreetMap|OCHA_reference"

        selected.loc[
            reviewed,
            "reference_date",
        ] = reference_date

        selected.loc[
            reviewed,
            "verification_status",
        ] = "cross_source_reviewed"

    selected = selected.rename(
        columns={
            "@id": "obstacle_id",
            "barrier": "obstacle_type",
            "@lat": "lat",
            "@lon": "lon",
        }
    )

    prepared = selected[
        [
            "obstacle_id",
            "display_name",
            "obstacle_type",
            "access",
            "lat",
            "lon",
            "source",
            "reference_date",
            "current_status",
            "verification_status",
            "selection_reason",
        ]
    ].copy()

    prepared = prepared.drop_duplicates(
        subset=["obstacle_id"],
        keep="first",
    )

    prepared = prepared.sort_values(
        by=[
            "verification_status",
            "obstacle_type",
            "display_name",
        ],
        na_position="last",
    ).reset_index(drop=True)

    if prepared.empty:
        raise ValueError(
            "Obstacle preparation produced an empty dataset."
        )

    return prepared


# ---------------------------------------------------------------------------
# Output
# ---------------------------------------------------------------------------

def save_dataset(
    dataframe: pd.DataFrame,
    output_path: Path,
) -> None:
    """Write a processed dataset without modifying its raw source."""

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    dataframe.to_csv(
        output_path,
        index=False,
        encoding="utf-8-sig",
    )


def main() -> None:
    """Build all processed datasets required by the prototype."""

    logger.info("Preparing POI data...")
    pois = prepare_pois()
    save_dataset(pois, POIS_OUTPUT)

    logger.info("Preparing obstacle data...")
    obstacles = prepare_obstacles()
    save_dataset(obstacles, OBSTACLES_OUTPUT)

    logger.info("Data preparation completed successfully.")
    logger.info("Clean POIs: %s", f"{len(pois):,}")
    logger.info("Obstacle candidates: %s", f"{len(obstacles):,}")
    logger.info("POI output: %s", POIS_OUTPUT)
    logger.info("Obstacle output: %s", OBSTACLES_OUTPUT)


if __name__ == "__main__":
    main()