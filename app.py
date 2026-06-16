import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path

# =====================================================
# PAGE CONFIGURATION
# =====================================================
st.set_page_config(
    page_title="AI Customer Churn Dashboard",
    page_icon="📊",
    layout="wide"
)

# =====================================================
# PATHS
# =====================================================
BASE_DIR = Path(__file__).resolve().parent

# =====================================================
# LOAD DATA
# =====================================================
@st.cache_data
def load_data():
    risk_report = pd.read_csv(
        BASE_DIR / "reports" / "customer_risk_report.csv"
    )

    high_risk = pd.read_csv(
        BASE_DIR / "reports" / "high_risk_customers.csv"
    )

    cleaned_data = pd.read_csv(
        BASE_DIR / "Data" / "cleaned_telco.csv"
    )

    return risk_report, high_risk, cleaned_data


@st.cache_resource
def load_model():
    return joblib.load(
        BASE_DIR / "models" / "churn_model.pkl"
    )


try:
    risk_report, high_risk, cleaned_data = load_data()
    model = load_model()

except Exception as e:
    st.error(f"Error loading files:\n{e}")
    st.stop()

# =====================================================
# HEADER
# =====================================================
st.title("📊 AI-Powered Customer Churn Dashboard")

st.write(
    "Predicting customer churn probability and providing "
    "business retention recommendations."
)

# =====================================================
# SIDEBAR
# =====================================================
st.sidebar.title("📌 Navigation")

page = st.sidebar.radio(
    "Select Section",
    [
        "Dashboard Overview",
        "High-Risk Customers",
        "Customer Search",
        "Feature Importance",
        "Download Reports",
        "About Project"
    ]
)

# =====================================================
# DASHBOARD OVERVIEW
# =====================================================
if page == "Dashboard Overview":

    st.header("📈 Business KPIs")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric(
            "Total Customers",
            f"{len(risk_report):,}"
        )

    with col2:
        st.metric(
            "High-Risk Customers",
            f"{len(high_risk):,}"
        )

    with col3:
        avg_risk = risk_report[
            "RiskScore_Percentage"
        ].mean()

        st.metric(
            "Average Risk Score",
            f"{avg_risk:.2f}%"
        )

    with col4:
        churn_rate = (
            cleaned_data["Churn"].mean() * 100
        )

        st.metric(
            "Historical Churn Rate",
            f"{churn_rate:.2f}%"
        )

    st.success(
        f"🚨 {len(high_risk)} customers require immediate retention action."
    )

    st.markdown("---")

    st.subheader("Risk Score Distribution")

    fig, ax = plt.subplots(figsize=(10, 4))

    ax.hist(
        risk_report["RiskScore_Percentage"],
        bins=20
    )

    ax.set_xlabel("Risk Score (%)")
    ax.set_ylabel("Customers")
    ax.set_title("Distribution of Customer Risk Scores")

    st.pyplot(fig)

# =====================================================
# HIGH-RISK CUSTOMERS
# =====================================================
elif page == "High-Risk Customers":

    st.header("🚨 High-Risk Customer Action List")

    st.write(
        f"Total High-Risk Customers: {len(high_risk)}"
    )

    st.dataframe(
        high_risk,
        use_container_width=True
    )

# =====================================================
# CUSTOMER SEARCH
# =====================================================
elif page == "Customer Search":

    st.header("🔍 Customer Search")

    customer_id = st.text_input(
        "Enter Customer ID"
    ).strip()

    if customer_id:

        customer = risk_report[
            risk_report["customerID"] == customer_id
        ]

        if not customer.empty:

            customer = customer.iloc[0]

            st.success("Customer Found")

            col1, col2, col3 = st.columns(3)

            with col1:
                st.metric(
                    "Risk Score",
                    f"{customer['RiskScore_Percentage']}%"
                )

            with col2:
                st.metric(
                    "Tenure",
                    customer["tenure"]
                )

            with col3:
                st.metric(
                    "Monthly Charges",
                    f"${customer['MonthlyCharges']}"
                )

            st.write("### Recommendation")

            st.info(
                customer["Recommendation"]
            )

            st.dataframe(
                pd.DataFrame([customer]),
                use_container_width=True
            )

        else:
            st.warning(
                "Customer ID not found."
            )

# =====================================================
# FEATURE IMPORTANCE
# =====================================================
elif page == "Feature Importance":

    st.header("📌 Top Churn Drivers")

    try:

        classifier = model.named_steps["model"]

        feature_names = cleaned_data.drop(
            "Churn",
            axis=1
        ).columns

        importance = classifier.feature_importances_

        imp_df = pd.DataFrame({
            "Feature": feature_names,
            "Importance": importance
        })

        imp_df = imp_df.sort_values(
            "Importance",
            ascending=False
        ).head(10)

        fig, ax = plt.subplots(figsize=(10, 6))

        ax.barh(
            imp_df["Feature"],
            imp_df["Importance"]
        )

        ax.set_title(
            "Top 10 Features Driving Churn"
        )

        ax.invert_yaxis()

        st.pyplot(fig)

        st.dataframe(
            imp_df,
            use_container_width=True
        )

    except Exception as e:

        st.error(
            f"Unable to generate feature importance:\n{e}"
        )

# =====================================================
# DOWNLOAD REPORTS
# =====================================================
elif page == "Download Reports":

    st.header("⬇️ Download Reports")

    st.download_button(
        "Download High-Risk Customers",
        high_risk.to_csv(index=False),
        file_name="high_risk_customers.csv",
        mime="text/csv"
    )

    st.download_button(
        "Download Full Risk Report",
        risk_report.to_csv(index=False),
        file_name="customer_risk_report.csv",
        mime="text/csv"
    )

    st.success("Reports ready for download.")

# =====================================================
# ABOUT PROJECT
# =====================================================
elif page == "About Project":

    st.header("ℹ️ About This Project")

    st.markdown("""
### AI-Powered Customer Retention System

Developed to predict telecom customer churn using machine learning.

### Technologies Used

- Python
- Pandas
- Scikit-Learn
- Random Forest
- GridSearchCV
- Streamlit
- Matplotlib

### Business Impact

- Evaluated **7,043 customers**
- Identified high-risk customers
- Generated personalized retention strategies
- Improved churn detection recall significantly

### Developed By

**Asad Ali**  
BS Artificial Intelligence (4th Semester)  
Aror University of Art, Architecture and Heritage
""")