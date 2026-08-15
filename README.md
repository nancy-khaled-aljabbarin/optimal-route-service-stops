@'
# Dalili AI — Smart Addressing and Delivery in Palestine

Dalili AI is an Arabic-first, multilingual-aware prototype that converts unstructured Palestinian descriptive addresses into probable geographic locations and recommends delivery routes while considering potential road obstacles.

## The Problem

Palestinian customers frequently use descriptive addresses such as:

> البيرة، عند الكلية العصرية الجامعية، قريب من مستشفى رام الله الحكومي.

This can increase delivery calls, travel time, fuel consumption, failed deliveries, and financial risk for cash-on-delivery orders.

## Our Solution

Dalili AI provides:

- Palestinian Arabic address normalization and interpretation
- Landmark, locality, and destination-type extraction
- Matching against local OpenStreetMap points of interest
- Top-3 location candidates with uncertainty-aware decisions
- Customer confirmation or one-time GPS Pin for ambiguous addresses
- A reusable Smart Address ID after confirmation
- Route comparison using distance, duration, and potential obstacles
- A Streamlit interface for customers and delivery drivers
- Local address analysis without sending the text to an external AI service

## AI Engine

The prototype uses a hybrid geospatial NLP engine:

- Arabic text normalization
- Palestinian dialect lexicon
- Character-level TF-IDF
- RapidFuzz approximate matching
- Locality and destination-type detection
- Spatial and semantic reranking
- Confidence and uncertainty guardrails

Model identifier:

`char_tfidf + rapidfuzz + spatial_reranking + uncertainty_gate`

## Data

The prototype currently includes:

- 4,646 cleaned local POIs from OpenStreetMap
- 46 potential road-obstacle candidates
- 800 synthetic address cases
- 200 unique synthetic destinations
- 30 team-authored, real-world-style stress-test descriptions

The obstacle dataset represents possible geographic obstacles. Their current live status is not assumed unless confirmed by a time-sensitive trusted source.

## Prototype Evaluation

On a destination-separated synthetic test set:

- Top-1 accuracy: 92.66%
- Top-3 accuracy: 100%
- Within 100 metres: 100%
- Guardrail safety rate: 100%
- Mean response latency: 56.9 ms

These are synthetic prototype regression-test results, not field-measured accuracy.

A separate 30-description team-authored stress test exposed limited coverage for vague village descriptions. In such cases, the system safely requests a one-time GPS Pin instead of inventing a location. Confirmed addresses can then enrich the Palestinian smart-address database.

## Project Structure

```text
smart_address_ai/
├── app.py
├── requirements.txt
├── src/
│   ├── address_engine.py
│   ├── prepare_data.py
│   ├── generate_demo_orders.py
│   ├── evaluate_engine.py
│   └── evaluate_field_30.py
└── data/
    ├── raw/
    ├── demo/
    └── processed/
