
import streamlit as st
import pandas as pd
import joblib

# ==========================================
# 1. PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Credit Card Default Prediction",
    page_icon="💳",
    layout="wide"
)

st.title("💳 Credit Card Default Prediction")
st.write(
    "Upload customer information in CSV format to predict "
    "the likelihood of credit card default."
)

# ==========================================
# 2. LOAD TRAINED MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("models/logistic_regression_model.pkl")

model = load_model()

# ==========================================
# 3. DEFINE REQUIRED INPUT COLUMNS
# ==========================================

required_columns = [
    "LIMIT_BAL", "SEX", "EDUCATION", "MARRIAGE", "AGE",
    "PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6",
    "BILL_AMT1", "BILL_AMT2", "BILL_AMT3",
    "BILL_AMT4", "BILL_AMT5", "BILL_AMT6",
    "PAY_AMT1", "PAY_AMT2", "PAY_AMT3",
    "PAY_AMT4", "PAY_AMT5", "PAY_AMT6"
]

# ==========================================
# 4. DOWNLOAD CSV TEMPLATE
# ==========================================

st.subheader("Step 1: Download CSV Template")

# Generate an empty CSV template using the required input columns
template = pd.DataFrame(columns=required_columns)

st.download_button(
    label="📥 Download CSV Template",
    data=template.to_csv(index=False),
    file_name="credit_card_input_template.csv",
    mime="text/csv"
)

st.info(
    "Fill in the template with customer information. "
    "Each row represents one customer. Do not change the column names."
)


# ==========================================
# 4A. USER INSTRUCTIONS
# ==========================================

st.subheader("Instructions for Preparing the CSV File")

st.write(
    "Review the following instructions before completing "
    "and uploading your customer data."
)

with st.expander("1. Customer Profile"):
    st.markdown("""
    | Variable | Meaning | Values |
    |---|---|---|
    | SEX | Customer gender | 1 = Male, 2 = Female |
    | EDUCATION | Education level | 1 = Graduate School, 2 = University, 3 = High School |
    | MARRIAGE | Marital status | 1 = Married, 2 = Single |
    | AGE | Customer age | Age in years |
    """)

with st.expander("2. Credit Information"):
    st.markdown("""
    | Variable | Meaning |
    |---|---|
    | LIMIT_BAL | Assigned credit limit in NT dollars |
    """)

with st.expander("3. Repayment History"):
    st.markdown("""
    These variables represent previous repayment statuses.

    | Variable | Period |
    |---|---|
    | PAY_0 | September 2005 |
    | PAY_2 | August 2005 |
    | PAY_3 | July 2005 |
    | PAY_4 | June 2005 |
    | PAY_5 | May 2005 |
    | PAY_6 | April 2005 |

    **Repayment status codes:**

    | Code | Meaning |
    |---|---|
    | -2 | No consumption during the period |
    | -1 | Paid duly |
    | 0 | Use of revolving credit |
    | 1 | Payment delay of 1 month |
    | 2 | Payment delay of 2 months |
    | 3–8 | Payment delay of 3–8 months |
    """)

with st.expander("4. Billing Information"):
    st.markdown("""
    These variables represent historical bill statement amounts.

    | Variable | Period |
    |---|---|
    | BILL_AMT1 | September 2005 |
    | BILL_AMT2 | August 2005 |
    | BILL_AMT3 | July 2005 |
    | BILL_AMT4 | June 2005 |
    | BILL_AMT5 | May 2005 |
    | BILL_AMT6 | April 2005 |

    All amounts should be entered in NT dollars.
    """)

with st.expander("5. Payment Information"):
    st.markdown("""
    These variables represent historical payment amounts.

    | Variable | Period |
    |---|---|
    | PAY_AMT1 | September 2005 |
    | PAY_AMT2 | August 2005 |
    | PAY_AMT3 | July 2005 |
    | PAY_AMT4 | June 2005 |
    | PAY_AMT5 | May 2005 |
    | PAY_AMT6 | April 2005 |

    All amounts should be entered in NT dollars.
    """)

with st.expander("6. Important Upload Guidelines"):
    st.markdown("""
    - Use the provided CSV template.
    - Do not change the column names.
    - Each row represents one customer.
    - Enter numerical values only.
    - Use the specified codes for categorical variables and repayment statuses.
    - Do not leave required input fields empty.
    - Do not include `default payment next month`; the application predicts this value.
    - The `ID` column is optional and is not used by the prediction model.
    """)




# ==========================================
# 5. UPLOAD CUSTOMER DATA
# ==========================================

st.subheader("Step 2: Upload Customer Data")

uploaded_file = st.file_uploader(
    "Choose a completed CSV file",
    type=["csv"]
)

if uploaded_file is not None:

    try:
        input_df = pd.read_csv(uploaded_file)

        # Check required columns
        missing_columns = [
            col for col in required_columns
            if col not in input_df.columns
        ]

        if missing_columns:
            st.error(
                "Missing required columns: "
                + ", ".join(missing_columns)
            )

        elif input_df.empty:
            st.error("The uploaded CSV contains no customer records.")

        else:
            # Select features in the correct order
            X = input_df[required_columns].copy()

            # Check numeric values
            for col in required_columns:
                X[col] = pd.to_numeric(X[col], errors="coerce")

            if X.isnull().values.any():
                st.error(
                    "The CSV contains missing or non-numeric values. "
                    "Please correct the file and upload it again."
                )

            else:
                st.success(
                    f"Successfully uploaded {len(X)} customer record(s)."
                )

                st.subheader("Uploaded Customer Data")
                st.dataframe(input_df, use_container_width=True)

                # ==========================================
                # 6. GENERATE PREDICTIONS
                # ==========================================

                if st.button("🔍 Predict Credit Card Default"):

                    predictions = model.predict(X)
                    probabilities = model.predict_proba(X)[:, 1]

                    results_df = input_df.copy()

                    results_df["Prediction"] = [
                        "Likely to Default" if p == 1
                        else "Unlikely to Default"
                        for p in predictions
                    ]

                    results_df["Default Probability (%)"] = (
                        probabilities * 100
                    ).round(2)

                    st.subheader("Step 3: Prediction Results")

                    total_customers = len(results_df)
                    predicted_defaults = int((predictions == 1).sum())
                    predicted_non_defaults = int((predictions == 0).sum())

                    col1, col2, col3 = st.columns(3)

                    col1.metric("Total Customers", total_customers)
                    col2.metric("Likely to Default", predicted_defaults)
                    col3.metric("Unlikely to Default", predicted_non_defaults)

                    st.dataframe(
                        results_df,
                        use_container_width=True
                    )

                    # Download results
                    csv_results = results_df.to_csv(index=False).encode("utf-8")

                    st.download_button(
                        label="📥 Download Prediction Results",
                        data=csv_results,
                        file_name="credit_card_predictions.csv",
                        mime="text/csv"
                    )

    except Exception as e:
        st.error(f"Unable to process the uploaded file: {e}")

# ==========================================
# 7. FOOTER
# ==========================================

st.divider()

st.caption(
    "Credit Card Default Prediction using Logistic Regression. "
    "Predictions are estimates and should not be treated as "
    "guaranteed outcomes."
)
