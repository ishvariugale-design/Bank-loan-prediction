import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# ================= PAGE CONFIG =================

st.set_page_config(
    page_title="LoanSmart | Loan Prediction",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ================= CUSTOM CSS =================

st.markdown("""
<style>
.stApp {
    background-color: #F4F7FC;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

.main-title {
    font-size: 32px;
    font-weight: 800;
    color: #173D70;
}

.subtitle {
    color: #64748B;
    font-size: 15px;
}

div[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #E2E8F0;
    box-shadow: 0 2px 8px rgba(0,0,0,0.04);
}

div.stButton > button,
div.stFormSubmitButton > button {
    background: #173D70;
    color: white;
    border-radius: 10px;
    height: 48px;
    font-weight: 600;
    border: none;
}

div.stFormSubmitButton > button:hover {
    background: #245A96;
    color: white;
}

section[data-testid="stSidebar"] {
    background: #EAF0F9;
}

.result-card {
    background: white;
    padding: 22px;
    border-radius: 14px;
    border: 1px solid #E2E8F0;
    margin-top: 10px;
}
</style>
""", unsafe_allow_html=True)

# ================= LOAD MODEL =================

MODEL_PATH = Path(__file__).parent / "Logistic_model.pkl"

@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)

try:
    model = load_model()
    model_loaded = True
except Exception as e:
    st.error(f"Model loading error: {e}")
    st.stop()

# ================= SIDEBAR =================

with st.sidebar:

    st.markdown("## 🏦 LoanSmart")

    st.caption("Intelligent Loan Prediction System")

    st.divider()

    st.success("ML Model Connected")

    page = st.radio(
        "Navigation",
        [
            "🏠 Dashboard",
            "📝 Loan Application",
            "📊 Prediction Result",
            "ℹ️ About Project"
        ]
    )

    st.divider()

    st.markdown("### Model Information")
    st.write("Algorithm: Logistic Regression")
    st.write("Model: logistic_model.pkl")

    st.divider()

    st.caption("Loan Approval Prediction Project")

# ================= HEADER =================

st.markdown(
    '<div class="main-title">🏦 Loan Approval Dashboard</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">Smart loan eligibility prediction using Machine Learning</div>',
    unsafe_allow_html=True
)

st.write("")

# ================= FEATURE COLUMNS =================

FEATURE_COLUMNS = [
    "Gender",
    "Married",
    "Dependents",
    "Education",
    "Self_Employed",
    "ApplicantIncome",
    "CoapplicantIncome",
    "LoanAmount",
    "Loan_Amount_Term",
    "Credit_History",
    "Property_Area"
]

# ================= DASHBOARD PAGE =================

if page == "🏠 Dashboard":

    st.subheader("Welcome to LoanSmart 👋")

    st.write(
        "Analyze applicant information and predict "
        "whether a loan application is likely to be approved."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Prediction Model", "Logistic Regression")
    c2.metric("Input Features", "11")
    c3.metric("Model Status", "Active")

    st.write("")

    st.subheader("Dashboard Features")

    col1, col2 = st.columns(2)

    with col1:
        with st.container(border=True):
            st.markdown("### 📝 Loan Application")
            st.write(
                "Enter applicant details such as income, "
                "education, credit history and loan amount."
            )

    with col2:
        with st.container(border=True):
            st.markdown("### 📊 Prediction Analytics")
            st.write(
                "View loan prediction, approval probability "
                "and rejection probability."
            )

    col3, col4 = st.columns(2)

    with col3:
        with st.container(border=True):
            st.markdown("### 🔍 Decision Insights")
            st.write(
                "Review applicant information and "
                "model-influencing factors."
            )

    with col4:
        with st.container(border=True):
            st.markdown("### ⚡ Instant Prediction")
            st.write(
                "Get a prediction from your trained "
                "Machine Learning model."
            )

    st.info("Select Loan Application from the sidebar to begin.")

# ================= APPLICATION PAGE =================

elif page == "📝 Loan Application":

    st.subheader("📝 Applicant Information")

    st.write("Complete the form below to predict loan eligibility.")

    with st.form("loan_application"):

        st.markdown("#### 👤 Personal Information")

        col1, col2 = st.columns(2)

        with col1:

            gender = st.selectbox(
                "Gender",
                ["Male", "Female"]
            )

            married = st.selectbox(
                "Marital Status",
                ["Yes", "No"]
            )

            dependents = st.selectbox(
                "Number of Dependents",
                ["0", "1", "2", "3+"]
            )

        with col2:

            education = st.selectbox(
                "Education",
                ["Graduate", "Not Graduate"]
            )

            self_employed = st.selectbox(
                "Self Employed",
                ["No", "Yes"]
            )

        st.divider()

        st.markdown("#### 💰 Financial Information")

        col3, col4 = st.columns(2)

        with col3:

            applicant_income = st.number_input(
                "Applicant Income",
                min_value=0,
                value=5000,
                step=500
            )

            coapplicant_income = st.number_input(
                "Coapplicant Income",
                min_value=0.0,
                value=0.0,
                step=500.0
            )

            loan_amount = st.number_input(
                "Loan Amount (in thousands)",
                min_value=0.0,
                value=120.0,
                step=10.0
            )

        with col4:

            loan_amount_term = st.number_input(
                "Loan Term (months)",
                min_value=1.0,
                value=360.0,
                step=12.0
            )

            credit_history = st.selectbox(
                "Credit History",
                [1.0, 0.0],
                format_func=lambda x:
                "Good (1)" if x == 1.0 else "Bad (0)"
            )

            property_area = st.selectbox(
                "Property Area",
                ["Urban", "Semiurban", "Rural"]
            )

        st.divider()

        submitted = st.form_submit_button(
            "🔍 Predict Loan Status",
            use_container_width=True
        )

    # ================= PREDICTION =================

    if submitted:

        # IMPORTANT:
        # These encodings must match model training.

        encoded_data = {
            "Gender": 1 if gender == "Male" else 0,
            "Married": 1 if married == "Yes" else 0,
            "Dependents": 3 if dependents == "3+" else int(dependents),
            "Education": 0 if education == "Graduate" else 1,
            "Self_Employed": 1 if self_employed == "Yes" else 0,
            "ApplicantIncome": applicant_income,
            "CoapplicantIncome": coapplicant_income,
            "LoanAmount": loan_amount,
            "Loan_Amount_Term": loan_amount_term,
            "Credit_History": credit_history,
            "Property_Area": {
                "Rural": 0,
                "Semiurban": 1,
                "Urban": 2
            }[property_area]
        }

        input_data = pd.DataFrame(
            [encoded_data],
            columns=FEATURE_COLUMNS
        )

        try:

            prediction = model.predict(input_data)[0]

            classes = list(model.classes_)

            approved_class = next(
                (x for x in classes if x == 1 or x == "Y"),
                None
            )

            rejected_class = next(
                (x for x in classes if x == 0 or x == "N"),
                None
            )

            if approved_class is None or rejected_class is None:
                st.error(f"Unexpected model classes: {classes}")
                st.stop()

            is_approved = prediction == approved_class

            st.session_state["prediction"] = prediction
            st.session_state["approved_class"] = approved_class
            st.session_state["rejected_class"] = rejected_class
            st.session_state["input_data"] = input_data
            st.session_state["applicant"] = {
                "Gender": gender,
                "Married": married,
                "Dependents": dependents,
                "Education": education,
                "Self Employed": self_employed,
                "Applicant Income": applicant_income,
                "Coapplicant Income": coapplicant_income,
                "Loan Amount": loan_amount,
                "Loan Term": loan_amount_term,
                "Credit History": "Good" if credit_history == 1 else "Bad",
                "Property Area": property_area
            }

            if hasattr(model, "predict_proba"):

                probabilities = model.predict_proba(input_data)[0]

                st.session_state["approval_probability"] = (
                    probabilities[classes.index(approved_class)] * 100
                )

                st.session_state["rejection_probability"] = (
                    probabilities[classes.index(rejected_class)] * 100
                )

            st.success("Prediction completed successfully!")

            st.info(
                "Open Prediction Result from the sidebar "
                "to view your result."
            )

        except Exception as e:
            st.error(f"Prediction Error: {e}")

# ================= RESULT PAGE =================

elif page == "📊 Prediction Result":

    st.subheader("📊 Loan Prediction Analytics")

    if "prediction" not in st.session_state:

        st.warning(
            "No prediction available. Please complete a loan "
            "application first."
        )

    else:

        prediction = st.session_state["prediction"]
        approved_class = st.session_state["approved_class"]
        is_approved = prediction == approved_class

        if is_approved:

            st.success("🎉 Congratulations! Loan Approved")

            st.markdown("## ✅ LOAN APPROVED")

        else:

            st.error("❌ Sorry! Loan Rejected")

            st.markdown("## ❌ LOAN REJECTED")

        # Probability cards

        if "approval_probability" in st.session_state:

            col1, col2 = st.columns(2)

            approval = st.session_state["approval_probability"]
            rejection = st.session_state["rejection_probability"]

            col1.metric(
                "Approval Probability",
                f"{approval:.2f}%"
            )

            col2.metric(
                "Rejection Probability",
                f"{rejection:.2f}%"
            )

            st.write("### Prediction Confidence")

            st.progress(int(approval))

            chart_data = pd.DataFrame({
                "Outcome": ["Approval", "Rejection"],
                "Probability (%)": [approval, rejection]
            }).set_index("Outcome")

            st.bar_chart(chart_data)

        st.divider()

        # Applicant details

        st.subheader("👤 Applicant Profile")

        applicant = st.session_state["applicant"]

        with st.expander("View Applicant Details", expanded=True):

            st.dataframe(
                pd.DataFrame([applicant]),
                use_container_width=True,
                hide_index=True
            )

        # Rejection information

        if not is_approved:

            st.divider()

            st.subheader("🔍 Rejection Review")

            st.write(
                "Review the following applicant information. "
                "These checks are general guidance and do not "
                "represent verified causes of the model's decision."
            )

            if applicant["Credit History"] == "Bad":
                st.warning(
                    "Credit history is marked Bad. "
                    "Review previous repayment records."
                )
            else:
                st.info("Credit history is marked Good.")

            if applicant["Applicant Income"] == 0:
                st.warning(
                    "Applicant income is zero. Please verify the details."
                )

            if applicant["Loan Amount"] > applicant["Applicant Income"] * 0.05:
                st.warning(
                    "Review the requested loan amount in relation "
                    "to the applicant income."
                )

            st.caption(
                "These are general review suggestions, not "
                "confirmed rejection reasons."
            )

        else:

            st.divider()

            st.subheader("🎉 Approval Summary")

            st.write(
                "The trained model classified this application "
                "as approved. The final lending decision remains "
                "with the financial institution."
            )

# ================= ABOUT PAGE =================

elif page == "ℹ️ About Project":

    st.subheader("About LoanSmart")

    st.write(
        "LoanSmart is a Machine Learning application developed "
        "to predict loan approval status using applicant details."
    )

    st.markdown("### Technologies Used")

    st.markdown("""
    - Python
    - Streamlit
    - Pandas
    - Scikit-learn
    - Logistic Regression
    - Joblib
    """)

    st.markdown("### Project Objective")

    st.write(
        "The main objective is to simplify loan eligibility "
        "prediction by analyzing applicant information "
        "and using a trained classification model."
    )

    st.markdown("### Model Used")

    st.info("Logistic Regression - Binary Classification")