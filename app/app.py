import io
import requests
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from src.prediction.predict import tier_bands, predict, predict_batch

API_URL = {}

st.set_page_config(page_title="Churn Console", page_icon="📊", layout="wide")

_st_version = tuple(int(p) for p in st.__version__.split(".")[:2])
full_width = {"width": "stretch"} if _st_version >= (1, 50) else {"use_container_width": True}


INK, DIM, PANEL2, BORDER = "#E8E4DA", "#9CAD9F", "#1C2F25", "#2A3B33"

tier_colors = {"Low": "#6FCF97", "Medium": "#D8C96A", "High": "#E8913A"}

pages = ["Single Customer", "Batch Upload", "Test Data", "How it works"]


feature_columns = [
    "tenure", "MonthlyCharges", "Contract", "PaymentMethod", "InternetService", "PhoneService",
    "MultipleLines", "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
    "StreamingTV", "StreamingMovies",
]


def inject_css():
    st.markdown(
        f"""
        <style>
        section[data-testid="stSidebar"] button[kind="primary"],
        section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {{
            background: {PANEL2}; color: {INK}; border: 1px solid #E8B75D;
        }}
        section[data-testid="stSidebar"] button[kind="secondary"],
        section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {{
            background: transparent; border: 1px solid transparent; color: {DIM};
        }}
        .group-title {{ font-size: 11px; color: {DIM}; letter-spacing: 1px;
                        border-bottom: 1px solid {BORDER}; padding-bottom: 6px; margin: 6px 0 12px 0; }}
        .pill {{ display: inline-block; padding: 4px 14px; border-radius: 20px;
                 border: 1px solid; font-size: 13px; font-weight: 500; }}
        .segment-tag {{ background: #33513F; color: #6FCF97; padding: 3px 10px; border-radius: 5px;
                        font-family: monospace; font-size: 13px; }}
        .result-row {{ display: flex; justify-content: space-between; align-items: baseline;
                       padding: 10px 0; border-bottom: 1px solid {BORDER}; }}
        .result-label {{ color: {DIM}; font-size: 13px; }}
        .driver-row {{ display: flex; align-items: center; gap: 10px; margin: 9px 0; font-size: 13px; }}
        .driver-name {{ width: 128px; color: {INK}; }}
        .driver-bar-bg {{ flex: 1; height: 6px; background: {PANEL2}; border-radius: 3px; overflow: hidden; }}
        .driver-bar {{ height: 100%; border-radius: 3px; }}
        .driver-dir {{ width: 16px; text-align: center; font-weight: 600; }}
        .placeholder-box {{ border: 1.5px dashed {BORDER}; border-radius: 10px; padding: 36px 16px;
                            text-align: center; color: {DIM}; font-size: 14px; }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def tier_for(prob: float) -> str:
    if prob >= tier_bands[1]:
        return "High"
    if prob >= tier_bands[0]:
        return "Medium"
    return "Low"


def score_customer(inputs: dict) -> dict:
    response = requests.post(
        f"{API_URL}/predict",
        json={"input_data":inputs}
    )
    result = response.json()
    return {
        "prob": result["churn_prob"],
        "tier": result["risk"],
        "segment": result["segment"],
        "clv": result["CLV"],
        "action": result["recommended_action"],
        "drivers": result["drivers"],
    }


def score_batch(df: pd.DataFrame) -> pd.DataFrame | None:
    complete = df[~df[feature_columns].isna().any(axis=1)]
    st.session_state.batch_skipped = len(df) - len(complete)
    if complete.empty:
        st.error("Every row has a blank field, so nothing could be scored.")
        return None
    response = requests.post(
        f"{API_URL}/predict/batch",
        json={"rows": complete[feature_columns].to_dict(orient="records")},
    )
    return pd.DataFrame(response.json())


def gauge(prob: float) -> go.Figure:
    color = tier_colors[tier_for(prob)]
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            number={"suffix": "%", "valueformat": ".0f",
                    "font": {"size": 46, "family": "monospace", "color": color}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": DIM, "tickfont": {"color": DIM}},
                "bar": {"color": color, "thickness": 0.28},
                "bgcolor": PANEL2,
                "borderwidth": 0,
                "steps": [
                    {"range": [0, tier_bands[0] * 100], "color": "#1F3A2C"},
                    {"range": [tier_bands[0] * 100, tier_bands[1] * 100], "color": "#37321F"},
                    {"range": [tier_bands[1] * 100, 100], "color": "#3F2F1A"},
                ],
            },
        )
    )
    fig.update_layout(height=230, margin=dict(l=24, r=24, t=10, b=0),
                      paper_bgcolor="rgba(0,0,0,0)", font={"color": INK})
    return fig


def group_title(text: str):
    st.markdown(f'<div class="group-title">{text}</div>', unsafe_allow_html=True)


def result_row(label: str, value_html: str):
    st.markdown(
        f'<div class="result-row"><span class="result-label">{label}</span><span>{value_html}</span></div>',
        unsafe_allow_html=True,
    )


def render_drivers(drivers: list):
    group_title("TOP DRIVERS")
    biggest = max(abs(d["effect"]) for d in drivers) or 1.0
    rows = []
    for d in drivers:
        up = d["effect"] > 0
        color = tier_colors["High"] if up else tier_colors["Low"]
        width = max(6, round(abs(d["effect"]) / biggest * 100))
        rows.append(
            f'<div class="driver-row"><span class="driver-name">{d["feature"]}</span>'
            f'<div class="driver-bar-bg"><div class="driver-bar" style="width:{width}%;background:{color}"></div></div>'
            f'<span class="driver-dir" style="color:{color}">{"↑" if up else "↓"}</span></div>'
        )
    st.markdown("".join(rows), unsafe_allow_html=True)
    st.caption("Amber raises this customer's churn risk, green lowers it.")


def render_results(result: dict | None):
    st.subheader("Result")
    if result is None:
        st.markdown(
            '<div class="placeholder-box">Fill in the form and press <b>Score customer</b>.</div>',
            unsafe_allow_html=True,
        )
        return
    color = tier_colors[result["tier"]]
    st.plotly_chart(gauge(result["prob"]), **full_width, config={"displayModeBar": False})
    st.markdown(
        f'<div style="text-align:center;margin-bottom:8px;"><span class="pill" '
        f'style="color:{color};border-color:{color}66;background:{color}1f;">{result["tier"]} risk</span></div>',
        unsafe_allow_html=True,
    )
    result_row("Segment", f'<span class="segment-tag">{result["segment"]}</span>')
    result_row("Estimated CLV", f'<b style="font-family:monospace">${result["clv"]:,.0f}</b>')
    result_row("Recommended action", f'<span style="font-size:13px">{result["action"]}</span>')
    if result.get("drivers"):
        render_drivers(result["drivers"])



def page_single():
    st.title("Single Customer Prediction")
    st.caption("Score one customer and see churn risk, segment and lifetime value.")
    left, right = st.columns([2, 1], gap="large")

    with left:
        group_title("CUSTOMER PROFILE")
        c1, c2 = st.columns(2)
        tenure = c1.slider("Tenure (months)", 0, 72, 24)
        contract = c2.selectbox("Contract", ["Month-to-month", "One year", "Two year"])

        group_title("SERVICES")
        c1, c2, c3 = st.columns(3)
        phone = c1.selectbox("Phone service", ["Yes", "No"])
        if phone == "No":
            c2.selectbox("Multiple lines", ["No phone service"], key="lines_locked", disabled=True)
            lines = "No phone service"
        else:
            lines = c2.selectbox("Multiple lines", ["No", "Yes"], key="lines")
        internet = c3.selectbox("Internet service", ["Fiber optic", "DSL", "No"])

        no_internet = internet == "No"
        addons = {}
        cols = st.columns(3)
        for i, (key, label) in enumerate([
            ("OnlineSecurity", "Online security"), ("OnlineBackup", "Online backup"),
            ("DeviceProtection", "Device protection"), ("TechSupport", "Tech support"),
            ("StreamingTV", "Streaming TV"), ("StreamingMovies", "Streaming movies"),
        ]):
            with cols[i % 3]:
                if no_internet:
                    st.selectbox(label, ["No internet service"], key=f"{key}_locked", disabled=True)
                    addons[key] = "No internet service"
                else:
                    addons[key] = st.selectbox(label, ["No", "Yes"], key=key)

        group_title("BILLING")
        c1, c2 = st.columns(2)
        payment = c1.selectbox("Payment method", [
            "Electronic check", "Mailed check",
            "Bank transfer (automatic)", "Credit card (automatic)"])
        monthly = c2.number_input("Monthly charges ($)", min_value=0.0, max_value=200.0,
                                  value=70.0, step=0.5)

        inputs = {
            "tenure": tenure, "MonthlyCharges": monthly, "Contract": contract, "PaymentMethod": payment,
            "InternetService": internet, "PhoneService": phone, "MultipleLines": lines, **addons,
        }
        inputs = {col: inputs[col] for col in feature_columns}

        if st.button("Score customer", type="primary", **full_width):
            st.session_state.last_result = score_customer(inputs)

    with right:
        render_results(st.session_state.last_result)


def page_batch():
    st.title("Batch Upload")
    st.caption("Score a customer file and export prioritized retention targets.")

    template = pd.DataFrame(columns=["customerID"] + feature_columns).to_csv(index=False)
    st.download_button("Download blank template", template, "churn_template.csv", "text/csv")

    file = st.file_uploader("Upload CSV or XLSX", type=["csv", "xlsx"])
    if file is None:
        st.session_state.batch_file_id = None
        st.markdown(
            '<div class="placeholder-box">Upload a file with the same columns as the template.</div>',
            unsafe_allow_html=True,
        )
        return

    file_id = f"{file.name}:{file.size}"
    if st.session_state.get("batch_file_id") != file_id:
        st.session_state.batch_file_id = file_id
        st.session_state.batch_result = None  
        st.session_state.batch_skipped = 0

    df = pd.read_excel(file) if file.name.lower().endswith(".xlsx") else pd.read_csv(file)
    missing = [c for c in feature_columns if c not in df.columns]
    if missing:
        st.error(f"Your file is missing these columns: {', '.join(missing)}")
        return
    st.success(f"{len(df):,} customers loaded.")

    if st.button("Score file", type="primary"):
        st.session_state.batch_result = score_batch(df)

    results = st.session_state.batch_result
    if st.session_state.batch_skipped:
        st.warning(f"{st.session_state.batch_skipped:,} rows with blank fields were skipped.")
    if results is None:
        st.dataframe(df.head(20), **full_width, hide_index=True)
        return

    high = results[results["risk"] == "High"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Customers scored", f"{len(results):,}")
    m2.metric("High risk", f"{len(high):,}")
    m3.metric("CLV at risk", f"${high['CLV'].sum():,.0f}")
    m4.metric("Average churn probability", f"{results['churn_prob'].mean():.0%}")

    st.subheader("Customers per segment")
    st.bar_chart(results["segment"].value_counts())

    st.subheader("Results")
    st.dataframe(
        results,
        **full_width,
        hide_index=True,
        column_config={
            "churn_prob": st.column_config.NumberColumn("Churn probability", format="%.2f"),
            "CLV": st.column_config.NumberColumn("CLV", format="$%d"),
        },
    )
    st.download_button("Download results", results.to_csv(index=False), "churn_results.csv", "text/csv")


test_csv = """customerID,tenure,MonthlyCharges,Contract,PaymentMethod,InternetService,PhoneService,MultipleLines,OnlineSecurity,OnlineBackup,DeviceProtection,TechSupport,StreamingTV,StreamingMovies
HIGH-01,5,70.0,Month-to-month,Electronic check,Fiber optic,Yes,No,No,No,No,No,No,No
HIGH-02,2,95.0,Month-to-month,Electronic check,Fiber optic,Yes,No,No,No,No,No,Yes,Yes
MEDIUM-01,58,70.0,Month-to-month,Electronic check,Fiber optic,Yes,No,No,No,No,No,No,No
MEDIUM-02,65,70.0,Month-to-month,Electronic check,Fiber optic,Yes,No,No,No,No,No,No,No
LOW-01,70,55.0,Two year,Credit card (automatic),DSL,Yes,No,Yes,No,No,Yes,No,No
LOW-02-NO-INTERNET,60,25.0,Two year,Mailed check,No,Yes,No,No internet service,No internet service,No internet service,No internet service,No internet service,No internet service
NO-PHONE,10,45.0,One year,Electronic check,DSL,No,No phone service,No,No,No,No,No,No
BLANK-TENURE,,70.0,Month-to-month,Electronic check,Fiber optic,Yes,No,No,No,No,No,No,No
BLANK-PAYMENT,39,70.0,Month-to-month,,Fiber optic,Yes,No,No,No,No,No,No,No
"""


def page_tests():
    st.title("Test Data")
    st.caption("Values to try in the app, and a file to upload on the Batch page.")
    tests = pd.read_csv(io.StringIO(test_csv)).astype({"tenure": "Int64"})  # whole months, blank stays blank

    st.subheader("Single customer tests")
    st.caption(f"Type these into the form. Risk tiers: Low under {tier_bands[0]:.0%}, "
               f"Medium {tier_bands[0]:.0%} to {tier_bands[1]:.0%}, High {tier_bands[1]:.0%} and above.")
    single = tests[tests["customerID"].isin(["HIGH-01", "MEDIUM-01", "LOW-01"])].set_index("customerID").T
    single.columns = ["High risk", "Medium risk", "Low risk"]
    st.table(single.astype(str))
    st.caption("These are the expected tiers. The model's score decides the final result.")

    st.subheader("Batch test file")
    st.caption("Upload it on the Batch page. Two rows have a blank field, so 7 of the 9 customers should be scored.")
    st.download_button("Download test file", test_csv, "churn_test.csv", "text/csv")
    st.dataframe(tests, **full_width, hide_index=True)


def page_how():
    st.title("How it works")
    st.markdown("""
This system predicts the likelihood of a customer churning based on key usage and billing patterns.

Once you input customer details, the system processes the data through a machine learning pipeline that standardizes numerical inputs and encodes categorical information. The processed data is then passed into a trained Logistic Regression model.

The model outputs a probability score, which is translated into a clear risk level, helping you quickly identify whether a customer is likely to leave.

This allows you to not only see the prediction, but also understand the key drivers behind it, making it easier to take informed action.

Beyond the risk level, the system places each customer in one of four segments and estimates their lifetime value (CLV). Risk and value together decide the suggested action: a retention offer, protect and reward, or no action.
""")
    with st.expander("Limitations"):
        st.write(
            "CLV is a rough estimate: it assumes constant spend and no discount rate, so use it to compare "
            "customers and segments, not as an exact dollar amount. The recommended actions are hypotheses "
            "to test, not proven results."
        )


inject_css()
for key, default in {"page": pages[0], "last_result": None, "batch_result": None, "batch_skipped": 0}.items():
    st.session_state.setdefault(key, default)

with st.sidebar:
    st.header("Churn Console")
    st.markdown('<div class="nav-label">PREDICT</div>', unsafe_allow_html=True)
    nav = [("Single Customer", "PREDICT"), ("Batch Upload", "PREDICT"), ("Test Data", "TEST"), ("How it works", "ABOUT")]
    for label, section in nav:
        if label in ("Test Data", "How it works"):
            st.markdown(f'<div class="nav-label">{section}</div>', unsafe_allow_html=True)
        active = st.session_state.page == label
        if st.button(label, key=f"nav_{label}", type="primary" if active else "secondary",
                     **full_width):
            st.session_state.page = label
            st.rerun()
    st.markdown('<div class="nav-label">MODEL</div>', unsafe_allow_html=True)
    st.caption("Logistic Regression, calibrated")

{"Single Customer": page_single, "Batch Upload": page_batch, "Test Data": page_tests, "How it works": page_how}[
    st.session_state.page
]()