"""Dalili AI Streamlit prototype with comparable alternative routes."""

from __future__ import annotations

import hashlib
from pathlib import Path

import folium
import numpy as np
import pandas as pd
import requests
import streamlit as st
from streamlit_folium import st_folium

from src.address_engine import AddressEngine


PROJECT_DIR = Path(__file__).resolve().parent
POIS_PATH = PROJECT_DIR / "data" / "processed" / "pois_clean.csv"
OBSTACLES_PATH = PROJECT_DIR / "data" / "processed" / "obstacles_clean.csv"
OSRM_URL = "https://router.project-osrm.org/route/v1/driving"
ROUTE_OBSTACLE_RADIUS_M = 180

STATUS_AR = {
    "resolve": "تم تحديد الموقع بثقة",
    "show_top_3": "يرجى اختيار الموقع الصحيح",
    "request_pin": "نحتاج تثبيت الموقع",
    "request_clarification": "نحتاج توضيح العنوان",
}

STATUS_COLOR = {
    "resolve": "#15803d",
    "show_top_3": "#d97706",
    "request_pin": "#b91c1c",
    "request_clarification": "#b91c1c",
}


st.set_page_config(
    page_title="دليلي AI",
    page_icon="📍",
    layout="wide",
)

st.markdown(
    """
    <style>
      html, body, [class*="css"], .stApp { direction: rtl; text-align: right; }
      .block-container { padding-top: 1.5rem; max-width: 1200px; }
      .hero {
        padding: 1.2rem 1.4rem; border-radius: 18px;
        background: linear-gradient(135deg,#0f766e,#0f4c81);
        color: white; margin-bottom: 1rem;
      }
      .hero h1 { margin: 0; color: white; }
      .hero p { margin: .5rem 0 0; opacity: .95; }
      .status-card {
        border: 1px solid #e5e7eb; border-right: 6px solid var(--status);
        padding: 1rem; border-radius: 14px; background: white;
      }
      .small-note { color: #64748b; font-size: .88rem; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="جارٍ تجهيز محرك العنونة المحلي...")
def load_engine() -> AddressEngine:
    return AddressEngine(POIS_PATH)


@st.cache_data(show_spinner=False)
def load_obstacles() -> pd.DataFrame:
    if not OBSTACLES_PATH.exists():
        return pd.DataFrame()
    frame = pd.read_csv(OBSTACLES_PATH, encoding="utf-8-sig")
    required = {"lat", "lon", "display_name", "obstacle_type"}
    if not required.issubset(frame.columns):
        return pd.DataFrame()
    return frame.dropna(subset=["lat", "lon"]).copy()


def haversine_points_m(
    latitude: float,
    longitude: float,
    route_latitudes: np.ndarray,
    route_longitudes: np.ndarray,
) -> np.ndarray:
    radius = 6_371_008.8
    lat1 = np.radians(latitude)
    lon1 = np.radians(longitude)
    lat2 = np.radians(route_latitudes)
    lon2 = np.radians(route_longitudes)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    value = (
        np.sin(dlat / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    )
    return 2 * radius * np.arcsin(np.sqrt(np.clip(value, 0, 1)))


def nearby_route_obstacles(coordinates: list[list[float]]) -> list[dict[str, object]]:
    obstacles = load_obstacles()
    if obstacles.empty or not coordinates:
        return []

    route_lons = np.array([point[0] for point in coordinates], dtype=float)
    route_lats = np.array([point[1] for point in coordinates], dtype=float)
    warnings: list[dict[str, object]] = []

    for _, obstacle in obstacles.iterrows():
        distances = haversine_points_m(
            float(obstacle["lat"]),
            float(obstacle["lon"]),
            route_lats,
            route_lons,
        )
        minimum = float(distances.min())
        if minimum <= ROUTE_OBSTACLE_RADIUS_M:
            warnings.append({
                "name": str(obstacle.get("display_name", "عائق محتمل")),
                "type": str(obstacle.get("obstacle_type", "unknown")),
                "lat": float(obstacle["lat"]),
                "lon": float(obstacle["lon"]),
                "distance_m": round(minimum),
                "status": str(obstacle.get("current_status", "unknown")),
                "verification": str(obstacle.get("verification_status", "needs_review")),
            })
    return sorted(warnings, key=lambda item: item["distance_m"])


def request_routes(
    start_lat: float,
    start_lon: float,
    destination_lat: float,
    destination_lon: float,
) -> list[dict[str, object]]:
    url = (
        f"{OSRM_URL}/{start_lon},{start_lat};"
        f"{destination_lon},{destination_lat}"
    )
    response = requests.get(
        url,
        params={
            "overview": "full",
            "geometries": "geojson",
            "steps": "true",
            "alternatives": "3",
        },
        timeout=12,
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("code") != "Ok" or not payload.get("routes"):
        raise RuntimeError("لم تُرجع خدمة المسارات طريقًا صالحًا.")

    routes: list[dict[str, object]] = []
    for index, route in enumerate(payload["routes"]):
        coordinates = route["geometry"]["coordinates"]
        warnings = nearby_route_obstacles(coordinates)
        # Prototype risk penalty: ten minutes per potential obstacle. This is
        # transparent and not presented as a live closure prediction.
        risk_adjusted_seconds = float(route["duration"]) + 600 * len(warnings)
        routes.append({
            "index": index,
            "distance_m": float(route["distance"]),
            "duration_s": float(route["duration"]),
            "coordinates": coordinates,
            "steps": route.get("legs", [{}])[0].get("steps", []),
            "obstacles": warnings,
            "risk_adjusted_seconds": risk_adjusted_seconds,
        })

    return sorted(
        routes,
        key=lambda item: (
            item["risk_adjusted_seconds"],
            len(item["obstacles"]),
            item["duration_s"],
            item["distance_m"],
        ),
    )


def arabic_step(step: dict[str, object]) -> str:
    maneuver_value = step.get("maneuver", {})
    maneuver = maneuver_value if isinstance(maneuver_value, dict) else {}
    maneuver_type = str(maneuver.get("type", "continue"))
    modifier = str(maneuver.get("modifier", "straight"))
    road = str(step.get("name") or "الطريق")
    distance = round(float(step.get("distance", 0)))
    actions = {
        "depart": "انطلق",
        "arrive": "وصلت إلى الوجهة",
        "turn": "انعطف",
        "continue": "تابع",
        "new name": "تابع",
        "merge": "اندمج مع الطريق",
        "roundabout": "ادخل الدوار",
        "rotary": "ادخل الدوار",
    }
    directions = {
        "left": "يسارًا", "slight left": "قليلًا إلى اليسار",
        "sharp left": "بحدة إلى اليسار", "right": "يمينًا",
        "slight right": "قليلًا إلى اليمين", "sharp right": "بحدة إلى اليمين",
        "straight": "إلى الأمام", "uturn": "للعودة",
    }
    action = actions.get(maneuver_type, "تابع")
    direction = directions.get(modifier, "")
    if maneuver_type == "arrive":
        return f"{action} بعد نحو {distance} متر."
    return f"{action} {direction} عبر {road} لمسافة نحو {distance} متر."


def render_route_map(
    routes: list[dict[str, object]],
    selected_route_index: int,
    start_lat: float,
    start_lon: float,
    destination: dict[str, object],
) -> None:
    route = routes[selected_route_index]
    route_map = folium.Map(location=[start_lat, start_lon], zoom_start=13, control_scale=True)
    colors = ["#0f766e", "#2563eb", "#9333ea", "#ea580c"]
    for index, candidate_route in enumerate(routes):
        lat_lon = [[point[1], point[0]] for point in candidate_route["coordinates"]]
        is_selected = index == selected_route_index
        folium.PolyLine(
            lat_lon,
            color=colors[index % len(colors)] if is_selected else "#94a3b8",
            weight=7 if is_selected else 4,
            opacity=0.95 if is_selected else 0.55,
            tooltip=(
                f"المسار {index + 1}: "
                f"{candidate_route['distance_m'] / 1000:.2f} كم، "
                f"{candidate_route['duration_s'] / 60:.0f} دقيقة، "
                f"{len(candidate_route['obstacles'])} عائق محتمل"
            ),
        ).add_to(route_map)
    folium.Marker([start_lat, start_lon], tooltip="نقطة انطلاق المندوب",
                  icon=folium.Icon(color="blue", icon="play")).add_to(route_map)
    folium.Marker([destination["lat"], destination["lon"]], tooltip=str(destination["name"]),
                  icon=folium.Icon(color="green", icon="flag")).add_to(route_map)
    for warning in route["obstacles"]:
        folium.Marker(
            [warning["lat"], warning["lon"]],
            tooltip=f"عائق محتمل: {warning['name']}",
            icon=folium.Icon(color="orange", icon="warning-sign"),
        ).add_to(route_map)
    st_folium(route_map, height=450, use_container_width=True, returned_objects=[])


def readiness_score(
    address_confidence: float,
    customer_confirmed: bool,
    cod_order: bool,
    phone_confirmed: bool,
    obstacle_count: int,
) -> tuple[int, str]:
    score = 45 * address_confidence
    score += 25 if customer_confirmed else 0
    score += 15 if phone_confirmed else 0
    score += 10 if not cod_order else 0
    score += 5 if obstacle_count == 0 else max(0, 5 - 2 * obstacle_count)
    final = int(round(min(100, max(0, score))))
    if final >= 75:
        decision = "جاهز للإرسال"
    elif final >= 55:
        decision = "يحتاج تأكيدًا قبل تحريك المندوب"
    else:
        decision = "لا تحرّك المندوب قبل تثبيت الموقع"
    return final, decision


def smart_address_id(candidate: dict[str, object], normalized_address: str) -> str:
    raw = (
        f"{candidate['poi_id']}|{candidate['lat']:.6f}|"
        f"{candidate['lon']:.6f}|{normalized_address}"
    )
    token = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:10].upper()
    return f"PAL-{token}"


def candidate_label(index: int, candidate: dict[str, object]) -> str:
    return (
        f"{index + 1}. {candidate['name']} — "
        f"درجة المطابقة {candidate['score'] * 100:.1f}%"
    )


def render_map(candidates: list[dict[str, object]], selected_index: int) -> None:
    selected = candidates[selected_index]
    map_object = folium.Map(
        location=[selected["lat"], selected["lon"]],
        zoom_start=16,
        control_scale=True,
        tiles="OpenStreetMap",
    )

    for index, candidate in enumerate(candidates):
        is_selected = index == selected_index
        folium.Marker(
            location=[candidate["lat"], candidate["lon"]],
            tooltip=f"{index + 1}. {candidate['name']}",
            popup=(
                f"<b>{candidate['name']}</b><br>"
                f"النوع: {candidate['poi_type']}<br>"
                f"الدرجة: {candidate['score'] * 100:.1f}%"
            ),
            icon=folium.Icon(
                color="green" if is_selected else "blue",
                icon="info-sign",
            ),
        ).add_to(map_object)

    st_folium(
        map_object,
        width=None,
        height=430,
        returned_objects=[],
        use_container_width=True,
    )


st.markdown(
    """
    <div class="hero">
      <h1>📍 دليلي AI</h1>
      <p>محرك فلسطيني ذكي يحوّل العنوان الوصفي إلى موقع موثّق، مع درجة ثقة ورفض آمن للتخمين.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

left, right = st.columns([2, 1])
with left:
    address = st.text_area(
        "اكتب العنوان كما يقوله العميل",
        value=st.session_state.get(
            "address_text",
            "البيرة، عند الكلية العصرية الجامعية، قريب من مستشفى رام الله الحكومي",
        ),
        height=105,
        placeholder="مثال: رام الله، قرب المسجد، مقابل الصيدلية...",
    )
with right:
    st.markdown("#### حالة النظام")
    st.success("محرك العنونة يعمل محليًا دون إرسال العنوان لخدمة خارجية.")
    st.caption("الخريطة والمسار الجديدان يحتاجان إنترنت أو خريطة محمّلة مسبقًا.")

analyze = st.button("🔎 تحليل العنوان", type="primary", use_container_width=True)

if analyze:
    if not address.strip():
        st.warning("أدخلي عنوانًا وصفيًا أولًا.")
    else:
        with st.spinner("يحلّل دليلي العنوان ويقارن المعالم..."):
            engine = load_engine()
            st.session_state["address_text"] = address
            st.session_state["resolution"] = engine.resolve(address, top_k=3)
            st.session_state["selected_candidate"] = 0
            st.session_state.pop("confirmed_id", None)
            st.session_state.pop("customer_verified_location", None)
            st.session_state.pop("routes", None)
            st.session_state.pop("active_candidate", None)

result = st.session_state.get("resolution")

if result:
    status = str(result["status"])
    confidence = float(result["confidence"])
    candidates = list(result.get("candidates", []))
    customer_verified = bool(st.session_state.get("customer_verified_location", False))

    st.markdown("---")
    understanding = float(result.get("understanding_coverage", 0.0))
    metric1, metric2, metric3, metric4, metric5 = st.columns(5)
    metric1.metric("اكتمال فهم الوصف", f"{understanding * 100:.0f}%")
    metric2.metric("ثقة AI قبل التأكيد", f"{confidence * 100:.1f}%")
    metric3.metric(
        "حالة نقطة التسليم",
        "مثبتة من العميل ✅" if customer_verified else "بانتظار التأكيد",
    )
    metric4.metric("المنطقة المكتشفة", result.get("detected_locality") or "غير مؤكدة")
    metric5.metric("نوع الوجهة", result.get("detected_type") or "غير محدد")
    st.caption(
        "اكتمال الفهم يقيس العناصر التي استخرجها النظام، أما ثقة نقطة التسليم "
        "فتقيس القدرة على اختيار إحداثية واحدة من بين البدائل."
    )
    if customer_verified:
        st.success(
            "جاهزية نقطة التسليم: 100% — تم تثبيت المرشح بإجراء صريح من العميل. "
            "تبقى ثقة AI الأصلية ظاهرة للشفافية، لكنها لم تعد قرار الإرسال النهائي."
        )

    color = STATUS_COLOR.get(status, "#475569")
    st.markdown(
        f"""
        <div class="status-card" style="--status:{color}">
          <strong>{STATUS_AR.get(status, status)}</strong><br>
          <span class="small-note">الوجهة المستخرجة: {result.get('extracted_target','—')}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if candidates:
        st.markdown("### المواقع المرشحة")
        clarification = result.get("clarification")
        if clarification:
            st.warning(str(clarification.get("question", "اختاري الموقع المقصود")))
        options = list(range(len(candidates)))
        selected_index = st.radio(
            "اختاري الموقع المقصود",
            options,
            index=int(st.session_state.get("selected_candidate", 0)),
            format_func=lambda i: candidate_label(i, candidates[i]),
        )
        st.session_state["selected_candidate"] = selected_index
        selected = candidates[selected_index]
        st.session_state["active_candidate"] = selected

        detail_col, map_col = st.columns([1, 1.65])
        with detail_col:
            st.markdown(f"#### {selected['name']}")
            st.write(f"**النوع:** `{selected['poi_type']}`")
            st.write(f"**الإحداثيات:** `{selected['lat']:.6f}, {selected['lon']:.6f}`")
            st.write(f"**مطابقة النص:** {selected['text_score'] * 100:.1f}%")
            st.write(f"**المطابقة التقريبية:** {selected['fuzzy_score'] * 100:.1f}%")
            st.write(f"**توافق المنطقة:** {selected['locality_score'] * 100:.1f}%")

            maps_url = (
                "https://www.google.com/maps/search/?api=1&query="
                f"{selected['lat']},{selected['lon']}"
            )
            st.link_button("فتح الموقع في Google Maps", maps_url, use_container_width=True)

            if status == "request_pin" and not customer_verified:
                st.error("الثقة منخفضة: لا يتم إرسال المندوب قبل تثبيت الموقع.")

            if st.button("✅ نعم، هذا هو الموقع", use_container_width=True):
                st.session_state["confirmed_id"] = smart_address_id(
                    selected,
                    str(result["normalized_address"]),
                )
                st.session_state["customer_verified_location"] = True

            if st.button("📌 الموقع غير موجود — أرسل Pin", use_container_width=True):
                st.info("في النسخة التشغيلية يُرسل رابط تثبيت موقع واحد للعميل قبل تحريك المندوب.")

            if st.session_state.get("confirmed_id"):
                st.success(
                    "تم تأكيد العنوان الذكي: "
                    f"{st.session_state['confirmed_id']}\n\n"
                    "الموقع الآن مثبت من العميل، ويمكن استخدامه في الطلبات القادمة دون إعادة الوصف."
                )
                st.caption(
                    "هذا تأكيد مباشر من العميل، وليس رفعًا اصطناعيًا لثقة النموذج."
                )

            last_mile = result.get("last_mile_detail")
            if last_mile:
                st.info(f"تعليمات آخر مسافة التي فهمها النظام: {last_mile}")

        with map_col:
            render_map(candidates, selected_index)

        with st.expander("لماذا اختار النظام هذه النتيجة؟", expanded=False):
            for explanation in result.get("explanation", []):
                st.write(f"- {explanation}")
            st.caption(
                "كل إحداثية معروضة مرتبطة بمعلم في قاعدة OpenStreetMap المحلية؛ "
                "النظام لا يولّد إحداثيات من عنده."
            )
    else:
        st.error("لم نجد مرشحين موثوقين. اطلب تثبيت الموقع بدل التخمين.")

active_candidate = st.session_state.get("active_candidate")

if result and active_candidate:
    st.markdown("---")
    driver_tab, company_tab = st.tabs(["🚚 مسار المندوب", "🏢 قرار الشركة وCOD"])

    with driver_tab:
        st.markdown("### المسار الأفضل مع مراعاة العوائق المحتملة")
        st.caption(
            "يُنشأ المسار عبر OSRM عند توفر الإنترنت. بيانات العوائق مرجعية وحالتها "
            "الحالية غير مؤكدة؛ لا نعرضها كإغلاق حي."
        )

        start1, start2 = st.columns(2)
        with start1:
            start_lat = st.number_input(
                "خط عرض نقطة انطلاق المندوب",
                value=31.9038,
                format="%.6f",
            )
        with start2:
            start_lon = st.number_input(
                "خط طول نقطة انطلاق المندوب",
                value=35.2034,
                format="%.6f",
            )

        if st.button("🛣️ إنشاء أفضل مسار", type="primary", use_container_width=True):
            try:
                with st.spinner("جارٍ جلب المسارات وفحص العوائق..."):
                    st.session_state["routes"] = request_routes(
                        float(start_lat),
                        float(start_lon),
                        float(active_candidate["lat"]),
                        float(active_candidate["lon"]),
                    )
                    st.session_state.pop("selected_route_index", None)
                st.session_state["route_error"] = None
            except Exception as error:
                st.session_state["routes"] = None
                st.session_state["route_error"] = str(error)

        if st.session_state.get("route_error"):
            st.warning(
                "تعذر إنشاء مسار جديد عبر الإنترنت. ما زال تحليل العنوان والموقع "
                "يعملان محليًا. التفاصيل: " + st.session_state["route_error"]
            )

        routes = st.session_state.get("routes")
        if routes:
            comparison_rows = []
            for index, candidate_route in enumerate(routes):
                comparison_rows.append({
                    "المسار": "المقترح" if index == 0 else f"البديل {index}",
                    "المسافة (كم)": round(candidate_route["distance_m"] / 1000, 2),
                    "الزمن (دقيقة)": round(candidate_route["duration_s"] / 60),
                    "العوائق المحتملة": len(candidate_route["obstacles"]),
                    "الزمن بعد عقوبة المخاطر": round(
                        candidate_route["risk_adjusted_seconds"] / 60
                    ),
                })

            st.markdown("#### مقارنة المسارات")
            st.dataframe(
                pd.DataFrame(comparison_rows),
                hide_index=True,
                use_container_width=True,
            )

            route_choices = list(range(len(routes)))
            selected_route_index = st.radio(
                "اعرضي مسارًا على الخريطة",
                route_choices,
                index=0,
                horizontal=True,
                format_func=lambda index: (
                    "المسار المقترح"
                    if index == 0
                    else f"البديل {index}"
                ),
                key="selected_route_index",
            )
            route = routes[selected_route_index]
            obstacle_count = len(route["obstacles"])
            route_metrics = st.columns(4)
            route_metrics[0].metric("المسافة", f"{route['distance_m'] / 1000:.2f} كم")
            route_metrics[1].metric("الزمن المتوقع", f"{route['duration_s'] / 60:.0f} دقيقة")
            route_metrics[2].metric("المسارات المتاحة", len(routes))
            route_metrics[3].metric("عوائق محتملة", obstacle_count)

            if obstacle_count:
                st.warning(
                    f"رُصد {obstacle_count} عائق محتمل قرب المسار. "
                    "يُرتّب المسار حسب زمن الرحلة مع عقوبة مخاطرة شفافة؛ "
                    "الحالة ليست Live."
                )
                for warning in route["obstacles"][:5]:
                    st.write(
                        f"- {warning['name']} — على بعد نحو {warning['distance_m']} م "
                        f"من المسار — الحالة: {warning['status']} — "
                        f"التحقق: {warning['verification']}"
                    )
            else:
                st.success("لم يظهر عائق مسجل ضمن 180 مترًا من المسار المعروض.")

            with st.expander("تفاصيل العوائق في جميع المسارات", expanded=True):
                for index, candidate_route in enumerate(routes):
                    route_name = "المسار المقترح" if index == 0 else f"البديل {index}"
                    warnings = candidate_route["obstacles"]
                    if not warnings:
                        st.write(f"**{route_name}:** لا يوجد عائق مسجل ضمن 180 مترًا.")
                        continue
                    st.write(f"**{route_name}: {len(warnings)} عائق محتمل**")
                    for warning in warnings[:5]:
                        st.write(
                            f"- {warning['name']} — {warning['distance_m']} م عن المسار — "
                            f"الحالة: {warning['status']} — التحقق: {warning['verification']}"
                        )

            render_route_map(
                routes,
                selected_route_index,
                float(start_lat),
                float(start_lon),
                active_candidate,
            )

            with st.expander("وصف الطريق خطوة بخطوة", expanded=True):
                steps = route.get("steps", [])
                if steps:
                    for number, step in enumerate(steps, start=1):
                        st.write(f"{number}. {arabic_step(step)}")
                else:
                    st.info("لم توفر خدمة المسار تعليمات تفصيلية لهذه الرحلة.")

            navigation_url = (
                "https://www.google.com/maps/dir/?api=1"
                f"&origin={start_lat},{start_lon}"
                f"&destination={active_candidate['lat']},{active_candidate['lon']}"
                "&travelmode=driving"
            )
            st.link_button("فتح الملاحة في Google Maps", navigation_url, use_container_width=True)

    with company_tab:
        st.markdown("### درجة جاهزية إرسال الطلب")
        st.caption(
            "أداة قرار شفافة لتجنب تحريك طرد الدفع عند الاستلام قبل تأكيد العنوان؛ "
            "ليست نموذج احتيال ولا تصنف الأشخاص."
        )
        input1, input2, input3 = st.columns(3)
        with input1:
            cod_order = st.checkbox("الدفع عند الاستلام (COD)", value=True)
        with input2:
            customer_confirmed = st.checkbox(
                "العميل أكد الموقع",
                value=bool(st.session_state.get("confirmed_id")),
            )
        with input3:
            phone_confirmed = st.checkbox("تم تأكيد الطلب رقميًا/هاتفيًا", value=False)

        current_routes = st.session_state.get("routes") or []
        obstacle_count = len(current_routes[0]["obstacles"]) if current_routes else 0
        readiness, decision = readiness_score(
            float(result["confidence"]),
            customer_confirmed,
            cod_order,
            phone_confirmed,
            obstacle_count,
        )

        score1, score2, score3 = st.columns(3)
        score1.metric("جاهزية الإرسال", f"{readiness}%")
        score2.metric("ثقة العنوان", f"{float(result['confidence']) * 100:.1f}%")
        score3.metric("العوائق المحتملة", obstacle_count)

        if readiness >= 75:
            st.success(f"القرار: {decision}")
        elif readiness >= 55:
            st.warning(f"القرار: {decision}")
        else:
            st.error(f"القرار: {decision}")

        st.markdown("#### لماذا؟")
        st.write(f"- ثقة محرك العنوان: {float(result['confidence']) * 100:.1f}%.")
        st.write(f"- تأكيد العميل للموقع: {'نعم' if customer_confirmed else 'لا'}.")
        st.write(f"- تأكيد الطلب: {'نعم' if phone_confirmed else 'لا'}.")
        st.write(f"- طريقة الدفع: {'عند الاستلام' if cod_order else 'مدفوع مسبقًا'}.")
        st.write(f"- عوائق محتملة قرب المسار: {obstacle_count}.")
        st.info(
            "عند انخفاض الجاهزية، يرسل النظام للعميل طلب تأكيد أو Pin قبل خروج "
            "المندوب، ما يحوّل المكالمات أثناء الطريق إلى خطوة رقمية مسبقة."
        )

st.markdown("---")
st.caption(
    "Prototype بحثي: نتائج الاختبار الاصطناعي لا تُعد دقة ميدانية. "
    "بيانات العوائق والحالة الحية تحتاج مصدرًا زمنيًا موثوقًا."
)
