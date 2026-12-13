"""
San3a (صنعة) - تقدير السعر وترشيح الصنايعية (Streamlit).

شغّل النوتبوك أولاً لحفظ ./models/duration_model.joblib و ./models/tech_table.csv، وبعدها:
    pip install streamlit pandas numpy scikit-learn joblib
    streamlit run app.py

الملفات المطلوبة جنب بعض: app.py و pricing.py و recommender.py وفولدر models/
"""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

import pricing
from recommender import recommend

MODEL_DIR = Path(__file__).parent / "models"
MODEL_FILE = MODEL_DIR / "duration_model.joblib"
ALL_LABEL = "الكل"

SERVICE_LABELS = {
    "ac_repair": "صيانة وتصليح تكييفات",
    "appliance_repair": "تصليح أجهزة منزلية",
    "carpentry": "نجارة",
    "cleaning": "تنظيف",
    "delivery": "توصيل وطلبات",
    "electrical": "كهرباء",
    "furniture_assembly": "فك وتركيب عفش",
    "furniture_moving": "نقل عفش",
    "it_support": "كمبيوتر ودعم فني",
    "locksmith": "مفاتيح وكوالين",
    "painting": "نقاشة ودهانات",
    "pest_control": "مكافحة حشرات",
    "plumbing": "سباكة",
    "roof_leak_repair": "عزل وتسريب أسطح",
    "satellite_installation": "تركيب دش وستالايت",
}

st.set_page_config(page_title="صنعة - تقدير السعر وترشيح الصنايعية", page_icon="🛠️", layout="centered")

st.markdown(
    """
    <style>
    .stApp, [data-testid="stAppViewContainer"] {
        direction: rtl;
        text-align: right;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_artifacts():
    art = joblib.load(MODEL_FILE)
    tech = pd.read_csv(MODEL_DIR / "tech_table.csv")
    areas_path = Path(__file__).parent / "egypt_areas_300k.csv"
    if areas_path.exists():
        area_df = pd.read_csv(areas_path, usecols=["governorate", "city", "area"]).drop_duplicates()
    else:
        area_df = tech[["governorate", "city", "area"]].dropna().drop_duplicates()
    return art, tech, area_df


def format_service(s):
    return SERVICE_LABELS.get(s, s.replace("_", " ").title())


def fmt_duration(minutes):
    """90 -> '1 ساعة و30 دقيقة'."""
    minutes = int(round(minutes))
    h, m = divmod(minutes, 60)
    if h and m:
        return f"{h} ساعة و{m} دقيقة"
    if h:
        return f"{h} ساعة"
    return f"{m} دقيقة"


# ------------------------------------------------------------------ UI ----- #
st.title("🛠️ دوّر على صنايعي")
st.caption("اختار الخدمة، والتطبيق بيتوقع مدة الشغلانة ويحسب السعر لوحده، وبعدين يرشحلك أنسب الصنايعية في منطقتك.")

if not MODEL_FILE.exists() or not (MODEL_DIR / "tech_table.csv").exists():
    st.error("ملفات الموديل مش موجودة. شغّل النوتبوك الأول (آخر خلية) عشان ينشئ فولدر `models/`.")
    st.stop()

art, tech, area_df = load_artifacts()
services = [s for s in art["categories"]["service_type"] if s in pricing.HOURLY_RATES]
if not services:
    st.error("مفيش خدمات ليها سعر ساعة في الموديل المحفوظ.")
    st.stop()

service = st.selectbox("نوع الخدمة", services, format_func=format_service)

govs = sorted(area_df["governorate"].dropna().unique())
c1, c2, c3 = st.columns(3)
gov = c1.selectbox("المحافظة", [ALL_LABEL] + govs)
cities = sorted(area_df.loc[area_df["governorate"] == gov, "city"].dropna().unique()) if gov != ALL_LABEL else []
city = c2.selectbox("المدينة / المركز", [ALL_LABEL] + cities, disabled=(gov == ALL_LABEL))
areas = (
    sorted(area_df.loc[(area_df["governorate"] == gov) & (area_df["city"] == city), "area"].dropna().unique())
    if (gov != ALL_LABEL and city != ALL_LABEL)
    else []
)
area = c3.selectbox("الحي / المنطقة", [ALL_LABEL] + areas, disabled=(gov == ALL_LABEL or city == ALL_LABEL))
top_k = st.slider("عايز كام صنايعي يظهروا؟", 1, 10, 5)

if st.button("احسب السعر ودوّر على صنايعية", type="primary"):
    try:
        q = pricing.quote(art, service)
    except ValueError as e:
        st.error(f"مقدرناش نحسب السعر للخدمة دي: {e}")
        st.stop()

    st.subheader("تقدير السعر")
    m1, m2 = st.columns(2)
    m1.metric("المدة المتوقعة", fmt_duration(q["duration_minutes"]))
    m2.metric("سعر الساعة", f"{q['hourly_rate_egp']:,.2f} جنيه")
    m3, m4, m5 = st.columns(3)
    m3.metric("أجر الصنايعي", f"{q['labor_cost_egp']:,.2f} جنيه")
    m4.metric(f"عمولة التطبيق ({art.get('commission_rate', pricing.COMMISSION_RATE):.0%})", f"{q['app_commission_egp']:,.2f} جنيه")
    m5.metric("إجمالي العميل", f"{q['customer_total_egp']:,.2f} جنيه")
    st.caption(
        f"المدة المعتادة للخدمة دي بين {fmt_duration(q['range_low_minutes'])} و{fmt_duration(q['range_high_minutes'])}، "
        f"يعني الإجمالي ممكن يتراوح تقريباً بين {q['total_low_egp']:,.0f} و{q['total_high_egp']:,.0f} جنيه."
    )
    st.caption(
        "التقدير مبني على متوسط مدة الخدمة دي من شغلانات سابقة، ومش بيفرّق بين شغلانة صغيرة وكبيرة. "
        "الخامات وقطع الغيار غير داخلة في الحساب إلا لو تم تحديدها بشكل منفصل."
    )
    if q["rate_is_provisional"]:
        st.warning("سعر الساعة للخدمة دي مبدئي وبانتظار اعتماد الفريق.")

    sel_gov = None if gov == ALL_LABEL else gov
    sel_city = None if city == ALL_LABEL else city
    sel_area = None if area == ALL_LABEL else area

    # price-fit is measured against the quoted customer total (technician avg_price uses the same hourly rates).
    res = recommend(tech, service, sel_gov, sel_city, sel_area, q["customer_total_egp"], top_k)
    if res.empty:
        st.warning("مفيش صنايعية متاحين للخدمة دي حالياً.")
    else:
        st.subheader("أنسب الصنايعية ليك")
        if sel_area:
            in_exact_area = int(((res["city"] == sel_city) & (res["area"] == sel_area)).sum())
            if in_exact_area == 0:
                st.info(f"مفيش صنايعية مسجلين في **{sel_area}** للخدمة دي حالياً، فجبنالك أقرب ناس في **{sel_city}**.")
            elif in_exact_area < len(res):
                st.info(f"لقينا **{in_exact_area}** في **{sel_area}** في الأول، وكملنالك الباقي من أقرب مناطق في **{sel_city}**.")
        elif sel_city:
            in_exact_city = int((res["city"] == sel_city).sum())
            if in_exact_city == 0:
                st.info(f"مفيش صنايعية مسجلين في **{sel_city}** للخدمة دي حالياً، فجبنالك أقرب ناس في **{sel_gov}**.")
            elif in_exact_city < len(res):
                st.info(f"لقينا **{in_exact_city}** في **{sel_city}** في الأول، وكملنالك الباقي من نفس المحافظة (**{sel_gov}**).")

        st.dataframe(
            res.rename(
                columns={
                    "technician_id": "الكود",
                    "technician_name": "الاسم",
                    "governorate": "المحافظة",
                    "city": "المدينة",
                    "area": "المنطقة / الحي",
                    "n_jobs": "عدد الشغلانات",
                    "avg_rating": "التقييم",
                    "avg_price": "سعره المعتاد (جنيه)",
                    "avg_response": "سرعة الرد (دقيقة)",
                    "score": "نسبة التطابق",
                }
            ),
            hide_index=True,
            column_config={
                "نسبة التطابق": st.column_config.ProgressColumn(
                    "نسبة التطابق", min_value=0.0, max_value=1.0, format="%.2f"
                )
            },
        )