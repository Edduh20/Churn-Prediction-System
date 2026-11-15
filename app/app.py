# """Churn Console: Streamlit UI skeleton.
#
# The layout, navigation and form are real. Scoring is stubbed with demo values.
# To connect the models later, replace score_customer() and score_batch() with the
# real prediction module and set DEMO_MODE = False.
# """
# import numpy as np
# import pandas as pd
# import plotly.graph_objects as go
# import streamlit as st
#
# st.set_page_config(page_title="Churn Console", page_icon="📊", layout="wide")
#
# DEMO_MODE = True
#
# # Full-width kwargs that work on old and new Streamlit (use_container_width was replaced by width)
# _ST_VERSION = tuple(int(p) for p in st.__version__.split(".")[:2])
# FULL_WIDTH = {"width": "stretch"} if _ST_VERSION >= (1, 50) else {"use_container_width": True}
#
# # ---------------------------------------------------------------- constants
# INK, DIM, PANEL, PANEL2, BORDER = "#E8E4DA", "#9CAD9F", "#17281F", "#1C2F25", "#2A3B33"
#
# TIER_BANDS = (0.15, 0.30)  # Low < 0.15 <= Medium < 0.30 <= High
# TIER_COLORS = {"Low": "#6FCF97", "Medium": "#D8C96A", "High": "#E8913A"}
#
# PAGES = ["Single Customer", "Batch Upload", "How it works"]
#
# # Column order must match the training data
# FEATURE_COLUMNS = [
#     "gender", "SeniorCitizen", "Partner", "Dependents", "tenure", "PhoneService",
#     "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
#     "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
#     "Contract", "PaperlessBilling", "PaymentMethod", "MonthlyCharges", "TotalCharges",
# ]
#
# DEMO_SEGMENTS = {
#     "At-risk high-spend newcomers": "Low-cost retention offer (e.g. move to a one-year contract)",
#     "Premium loyalists": "Protect and reward (early access, loyalty perks)",
#     "Loyal budget basics": "No action needed",
#     "New low-engagement": "Low-cost onboarding nudges only",
# }
#
#
# # --------------------------------------------------------------------- style
# def inject_css():
#     st.markdown(
#         f"""
#         <style>
#         @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600&family=IBM+Plex+Mono:wght@400;500;600&display=swap');
#         h1, h2, h3 {{ font-family: 'Space Grotesk', sans-serif; letter-spacing: 0.2px; }}
#         [data-testid="stMetricValue"] {{ font-family: 'IBM Plex Mono', monospace; }}
#         section[data-testid="stSidebar"] {{ background-color: #0C1712; border-right: 1px solid {BORDER}; }}
#         .nav-label {{ font-size: 11px; color: {DIM}; margin: 18px 0 6px 2px; letter-spacing: 1px; }}
#         /* active nav button: outlined instead of filled */
#         section[data-testid="stSidebar"] button[kind="primary"],
#         section[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {{
#             background: {PANEL2}; color: {INK}; border: 1px solid #E8B75D;
#         }}
#         section[data-testid="stSidebar"] button[kind="secondary"],
#         section[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {{
#             background: transparent; border: 1px solid transparent; color: {DIM};
#         }}
#         .group-title {{ font-size: 11px; color: {DIM}; letter-spacing: 1px;
#                         border-bottom: 1px solid {BORDER}; padding-bottom: 6px; margin: 6px 0 12px 0; }}
#         .pill {{ display: inline-block; padding: 4px 14px; border-radius: 20px;
#                  border: 1px solid; font-size: 13px; font-weight: 500; }}
#         .segment-tag {{ background: #33513F; color: #6FCF97; padding: 3px 10px; border-radius: 5px;
#                         font-family: 'IBM Plex Mono', monospace; font-size: 13px; }}
#         .result-row {{ display: flex; justify-content: space-between; align-items: baseline;
#                        padding: 10px 0; border-bottom: 1px solid {BORDER}; }}
#         .result-label {{ color: {DIM}; font-size: 13px; }}
#         .driver-row {{ display: flex; align-items: center; gap: 10px; margin: 9px 0; font-size: 13px; }}
#         .driver-name {{ width: 128px; color: {INK}; }}
#         .driver-bar-bg {{ flex: 1; height: 6px; background: {PANEL2}; border-radius: 3px; overflow: hidden; }}
#         .driver-bar {{ height: 100%; border-radius: 3px; }}
#         .driver-dir {{ width: 16px; text-align: center; font-weight: 600; }}
#         .placeholder-box {{ border: 1.5px dashed {BORDER}; border-radius: 10px; padding: 36px 16px;
#                             text-align: center; color: {DIM}; font-size: 14px; }}
#         </style>
#         """,
#         unsafe_allow_html=True,
#     )
#
#
# # ------------------------------------------------------------ scoring stubs
# def tier_for(prob: float) -> str:
#     if prob >= TIER_BANDS[1]:
#         return "High"
#     if prob >= TIER_BANDS[0]:
#         return "Medium"
#     return "Low"
#
#
# def score_customer(inputs: dict) -> dict:
#     """STUB: replace with the real prediction. Must return these keys.
#
#     drivers: the top 3 features by size of effect on this customer's churn risk.
#     effect > 0 raises the risk, effect < 0 lowers it (any consistent unit, e.g. log-odds).
#     """
#     prob = 0.48
#     return {
#         "prob": prob,
#         "tier": tier_for(prob),
#         "segment": "At-risk high-spend newcomers",
#         "clv": 250.0,
#         "action": DEMO_SEGMENTS["At-risk high-spend newcomers"],
#         "drivers": [
#             {"feature": "Contract", "effect": 0.82},
#             {"feature": "Tenure", "effect": 0.55},
#             {"feature": "Paperless billing", "effect": -0.20},
#         ],
#     }
#
#
# def score_batch(df: pd.DataFrame) -> pd.DataFrame:
#     """STUB: replace with the real batch prediction. Must return these columns."""
#     rng = np.random.default_rng(42)
#     n = len(df)
#     prob = rng.uniform(0.02, 0.85, n)
#     segments = rng.choice(list(DEMO_SEGMENTS), n)
#     out = pd.DataFrame(
#         {
#             "customerID": df["customerID"] if "customerID" in df.columns else np.arange(1, n + 1),
#             "churn_prob": prob.round(3),
#             "risk": [tier_for(p) for p in prob],
#             "segment": segments,
#             "CLV": (df["MonthlyCharges"].fillna(0).to_numpy() / np.maximum(prob, 1 / 60)).round(0)
#             if "MonthlyCharges" in df.columns
#             else np.zeros(n),
#         }
#     )
#     out["recommended_action"] = out["segment"].map(DEMO_SEGMENTS)
#     return out.sort_values("churn_prob", ascending=False).reset_index(drop=True)
#
#
# # ----------------------------------------------------------------- widgets
# def gauge(prob: float) -> go.Figure:
#     color = TIER_COLORS[tier_for(prob)]
#     fig = go.Figure(
#         go.Indicator(
#             mode="gauge+number",
#             value=prob * 100,
#             number={"suffix": "%", "valueformat": ".0f",
#                     "font": {"size": 46, "family": "IBM Plex Mono", "color": color}},
#             gauge={
#                 "axis": {"range": [0, 100], "tickcolor": DIM, "tickfont": {"color": DIM}},
#                 "bar": {"color": color, "thickness": 0.28},
#                 "bgcolor": PANEL2,
#                 "borderwidth": 0,
#                 "steps": [
#                     {"range": [0, TIER_BANDS[0] * 100], "color": "#1F3A2C"},
#                     {"range": [TIER_BANDS[0] * 100, TIER_BANDS[1] * 100], "color": "#37321F"},
#                     {"range": [TIER_BANDS[1] * 100, 100], "color": "#3F2F1A"},
#                 ],
#             },
#         )
#     )
#     fig.update_layout(height=230, margin=dict(l=24, r=24, t=10, b=0),
#                       paper_bgcolor="rgba(0,0,0,0)", font={"color": INK})
#     return fig
#
#
# def group_title(text: str):
#     st.markdown(f'<div class="group-title">{text}</div>', unsafe_allow_html=True)
#
#
# def result_row(label: str, value_html: str):
#     st.markdown(
#         f'<div class="result-row"><span class="result-label">{label}</span><span>{value_html}</span></div>',
#         unsafe_allow_html=True,
#     )
#
#
# def render_drivers(drivers: list):
#     group_title("TOP DRIVERS")
#     biggest = max(abs(d["effect"]) for d in drivers) or 1.0
#     rows = []
#     for d in drivers:
#         up = d["effect"] > 0
#         color = TIER_COLORS["High"] if up else TIER_COLORS["Low"]
#         width = max(6, round(abs(d["effect"]) / biggest * 100))
#         rows.append(
#             f'<div class="driver-row"><span class="driver-name">{d["feature"]}</span>'
#             f'<div class="driver-bar-bg"><div class="driver-bar" style="width:{width}%;background:{color}"></div></div>'
#             f'<span class="driver-dir" style="color:{color}">{"↑" if up else "↓"}</span></div>'
#         )
#     st.markdown("".join(rows), unsafe_allow_html=True)
#     st.caption("Amber raises this customer's churn risk, green lowers it.")
#
#
# def render_results(result: dict | None):
#     st.subheader("Result")
#     if result is None:
#         st.markdown(
#             '<div class="placeholder-box">Fill in the form and press <b>Score customer</b>.</div>',
#             unsafe_allow_html=True,
#         )
#         return
#     color = TIER_COLORS[result["tier"]]
#     st.plotly_chart(gauge(result["prob"]), **FULL_WIDTH, config={"displayModeBar": False})
#     st.markdown(
#         f'<div style="text-align:center;margin-bottom:8px;"><span class="pill" '
#         f'style="color:{color};border-color:{color}66;background:{color}1f;">{result["tier"]} risk</span></div>',
#         unsafe_allow_html=True,
#     )
#     result_row("Segment", f'<span class="segment-tag">{result["segment"]}</span>')
#     result_row("Estimated CLV", f'<b style="font-family:IBM Plex Mono,monospace">${result["clv"]:,.0f}</b>')
#     result_row("Recommended action", f'<span style="font-size:13px">{result["action"]}</span>')
#     if result.get("drivers"):
#         render_drivers(result["drivers"])
#     if DEMO_MODE:
#         st.caption("Demo values. The model is not connected yet.")
#
#
# # ------------------------------------------------------------------- pages
# def page_single():
#     st.title("Single Customer Prediction")
#     st.caption("Score one customer and see churn risk, segment and lifetime value.")
#     left, right = st.columns([2, 1], gap="large")
#
#     with left:
#         # ---- profile
#         group_title("CUSTOMER PROFILE")
#         c1, c2, c3 = st.columns(3)
#         gender = c1.selectbox("Gender", ["Female", "Male"])
#         partner = c2.selectbox("Partner", ["No", "Yes"])
#         dependents = c3.selectbox("Dependents", ["No", "Yes"])
#         senior = st.checkbox("Senior citizen")
#         c1, c2 = st.columns(2)
#         tenure = c1.slider("Tenure (months)", 0, 72, 24)
#         contract = c2.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
#
#         # ---- services (dependent fields lock automatically)
#         group_title("SERVICES")
#         c1, c2, c3 = st.columns(3)
#         phone = c1.selectbox("Phone service", ["Yes", "No"])
#         if phone == "No":
#             c2.selectbox("Multiple lines", ["No phone service"], key="lines_locked", disabled=True)
#             lines = "No phone service"
#         else:
#             lines = c2.selectbox("Multiple lines", ["No", "Yes"], key="lines")
#         internet = c3.selectbox("Internet service", ["Fiber optic", "DSL", "No"])
#
#         no_internet = internet == "No"
#         addons = {}
#         cols = st.columns(3)
#         for i, (key, label) in enumerate([
#             ("OnlineSecurity", "Online security"), ("OnlineBackup", "Online backup"),
#             ("DeviceProtection", "Device protection"), ("TechSupport", "Tech support"),
#             ("StreamingTV", "Streaming TV"), ("StreamingMovies", "Streaming movies"),
#         ]):
#             with cols[i % 3]:
#                 if no_internet:
#                     st.selectbox(label, ["No internet service"], key=f"{key}_locked", disabled=True)
#                     addons[key] = "No internet service"
#                 else:
#                     addons[key] = st.selectbox(label, ["No", "Yes"], key=key)
#
#         # ---- billing
#         group_title("BILLING")
#         c1, c2, c3 = st.columns(3)
#         payment = c1.selectbox("Payment method", [
#             "Electronic check", "Mailed check",
#             "Bank transfer (automatic)", "Credit card (automatic)"])
#         paperless = c2.selectbox("Paperless billing", ["Yes", "No"])
#         monthly = c3.number_input("Monthly charges ($)", min_value=0.0, max_value=200.0,
#                                   value=70.0, step=0.5)
#
#         inputs = {
#             "gender": gender, "SeniorCitizen": int(senior), "Partner": partner,
#             "Dependents": dependents, "tenure": tenure, "PhoneService": phone,
#             "MultipleLines": lines, "InternetService": internet, **addons,
#             "Contract": contract, "PaperlessBilling": paperless, "PaymentMethod": payment,
#             "MonthlyCharges": monthly,
#             # TotalCharges is derived, and left blank for brand-new customers
#             "TotalCharges": None if tenure == 0 else round(tenure * monthly, 2),
#         }
#         inputs = {col: inputs[col] for col in FEATURE_COLUMNS}
#
#         if st.button("Score customer", type="primary", **FULL_WIDTH):
#             st.session_state.last_result = score_customer(inputs)
#
#     with right:
#         render_results(st.session_state.last_result)
#
#
# def page_batch():
#     st.title("Batch Upload")
#     st.caption("Score a customer file and export prioritized retention targets.")
#
#     template = pd.DataFrame(columns=["customerID"] + FEATURE_COLUMNS).to_csv(index=False)
#     st.download_button("Download blank template", template, "churn_template.csv", "text/csv")
#
#     file = st.file_uploader("Upload CSV or XLSX", type=["csv", "xlsx"])
#     if file is None:
#         st.markdown(
#             '<div class="placeholder-box">Upload a file with the same columns as the template.</div>',
#             unsafe_allow_html=True,
#         )
#         return
#
#     df = pd.read_excel(file) if file.name.lower().endswith(".xlsx") else pd.read_csv(file)
#     missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
#     if missing:
#         st.error(f"Your file is missing these columns: {', '.join(missing)}")
#         return
#     st.success(f"{len(df):,} customers loaded.")
#
#     if st.button("Score file", type="primary"):
#         st.session_state.batch_result = score_batch(df)
#
#     results = st.session_state.batch_result
#     if results is None:
#         st.dataframe(df.head(20), **FULL_WIDTH, hide_index=True)
#         return
#
#     high = results[results["risk"] == "High"]
#     m1, m2, m3, m4 = st.columns(4)
#     m1.metric("Customers scored", f"{len(results):,}")
#     m2.metric("High risk", f"{len(high):,}")
#     m3.metric("CLV at risk", f"${high['CLV'].sum():,.0f}")
#     m4.metric("Average churn probability", f"{results['churn_prob'].mean():.0%}")
#
#     st.subheader("Customers per segment")
#     st.bar_chart(results["segment"].value_counts())
#
#     st.subheader("Results")
#     st.dataframe(
#         results,
#         **FULL_WIDTH,
#         hide_index=True,
#         column_config={
#             "churn_prob": st.column_config.NumberColumn("Churn probability", format="%.2f"),
#             "CLV": st.column_config.NumberColumn("CLV", format="$%d"),
#         },
#     )
#     st.download_button("Download results", results.to_csv(index=False), "churn_results.csv", "text/csv")
#     if DEMO_MODE:
#         st.caption("Demo values. The model is not connected yet.")
#
#
# def page_how():
#     st.title("How it works")
#     st.markdown("""
# This system predicts the likelihood of a customer churning based on key usage and billing patterns.
#
# Once you input customer details, the system processes the data through a machine learning pipeline that standardizes numerical inputs and encodes categorical information. The processed data is then passed into a trained Logistic Regression model.
#
# The model outputs a probability score, which is translated into a clear risk level, helping you quickly identify whether a customer is likely to leave.
#
# This allows you to not only see the prediction, but also understand the key drivers behind it, making it easier to take informed action.
#
# Beyond the risk level, the system places each customer in one of four segments and estimates their lifetime value (CLV). Risk and value together decide the suggested action: a retention offer, protect and reward, or no action.
# """)
#     with st.expander("Limitations"):
#         st.write(
#             "CLV is a rough estimate: it assumes constant spend and no discount rate, so use it to compare "
#             "customers and segments, not as an exact dollar amount. The recommended actions are hypotheses "
#             "to test, not proven results."
#         )
#
#
# # --------------------------------------------------------------------- main
# inject_css()
# for key, default in {"page": PAGES[0], "last_result": None, "batch_result": None}.items():
#     st.session_state.setdefault(key, default)
#
# with st.sidebar:
#     st.header("Churn Console")
#     st.markdown('<div class="nav-label">PREDICT</div>', unsafe_allow_html=True)
#     nav = [("Single Customer", "PREDICT"), ("Batch Upload", "PREDICT"), ("How it works", "ABOUT")]
#     for label, section in nav:
#         if label == "How it works":
#             st.markdown('<div class="nav-label">ABOUT</div>', unsafe_allow_html=True)
#         active = st.session_state.page == label
#         if st.button(label, key=f"nav_{label}", type="primary" if active else "secondary",
#                      **FULL_WIDTH):
#             st.session_state.page = label
#             st.rerun()
#     st.markdown('<div class="nav-label">MODEL</div>', unsafe_allow_html=True)
#     st.caption("Logistic Regression, calibrated" if not DEMO_MODE else "Not connected (demo)")
#
# {"Single Customer": page_single, "Batch Upload": page_batch, "How it works": page_how}[
#     st.session_state.page
# ]()