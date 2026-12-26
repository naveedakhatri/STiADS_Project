# Credit Card Default Prediction Using Logistic Regression

## 1. Project Overview

This project focuses on analysing and predicting credit card payment defaults using machine learning.

The project uses the **Default of Credit Card Clients** dataset from the UCI Machine Learning Repository. Exploratory Data Analysis (EDA) is performed to investigate the relationship between customer characteristics, historical repayment behaviour, credit limits and credit card default.

A Logistic Regression classification model is developed to predict whether a customer is likely to default on their credit card payment. The trained model is integrated into an interactive Streamlit web application that allows users to upload customer data and obtain predictions.

## 2. Project Objectives

1. To explore whether customer characteristics (SEX, EDUCATION, MARRIAGE and AGE) are associated with credit card default.
2. To investigate how customers' historical repayment behaviour influences their likelihood of credit card default.
3. To determine the relationship between customers' credit limits and credit card default.

## 3. Dataset

**Dataset:** Default of Credit Card Clients

**Original Source:** [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients)

**Dataset Creator:** I-Cheng Yeh

**Original Dataset Size:** 30,000 records

**Original Variables:** 23 explanatory features, an ID column and a target variable.

The dataset contains information about credit card customers, including:

- Customer demographics (gender, education, marital status and age).
- Credit limits.
- Historical repayment status over six months.
- Monthly bill statement amounts.
- Previous payment amounts.
- Credit card default status in the following month.

### Dataset Attribution

Yeh, I. (2009). *Default of Credit Card Clients* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H.

The dataset is licensed under the Creative Commons Attribution 4.0 International (CC BY 4.0) licence.

## 4. Data Preparation

The original dataset was cleaned before model development.

The following cleaning rules were applied:

- **EDUCATION:** Retained categories 1 (Graduate School), 2 (University) and 3 (High School). Other categories were excluded.
- **MARRIAGE:** Retained categories 1 (Married) and 2 (Single). Other categories were excluded.

After data cleaning, the final dataset contained **29,163 records and 25 columns**.

The original dataset is retained in the `dataset` folder alongside the cleaned dataset for reference and reproducibility.

## 5. Exploratory Data Analysis

Exploratory Data Analysis was conducted to investigate the three project objectives:

- Customer characteristics and credit card default.
- Historical repayment behaviour and credit card default.
- Credit limits and credit card default.

Statistical summaries and visualisations were used to examine differences in default rates and credit limits across customer groups.

## 6. Machine Learning Model

**Algorithm:** Logistic Regression

**Problem Type:** Supervised Binary Classification

The Logistic Regression model was selected to classify customers into two categories:

- 0 – No Default
- 1 – Default

### Model Development

- Input features: 23 customer-related variables.
- Preprocessing: StandardScaler.
- Model: Logistic Regression.
- Maximum iterations: 1,000.
- Train-test split: 80:20.
- Stratification: Applied to maintain the class distribution.
- Random state: 42.

A Scikit-learn Pipeline was used to combine feature standardisation and Logistic Regression.

### Model Evaluation

The model was evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion Matrix
- ROC-AUC

The final trained model is saved in the `models` folder.

## 7. Model Performance

The model achieved the following results on the test dataset:

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 81% |
| Default Precision | 75% |
| Default Recall | 23% |
| Default F1-score | 35% |
| ROC-AUC | 0.7182 |

Although the model achieved 81% accuracy, its ability to identify actual default cases remains limited. In particular, the default-class recall indicates that many actual defaulters were not correctly identified.

## 8. Streamlit Web Application

The trained Logistic Regression model is integrated into a Streamlit application.

The application allows users to:

- Download a CSV input template.
- Upload customer data in CSV format.
- Validate uploaded input data.
- Generate predictions for multiple customers.
- View predicted default status.
- View estimated default probabilities.
- Download prediction results as a CSV file.

### Prediction Outputs

- Likely to Default
- Unlikely to Default
- Default Probability (%)

## 9. Technologies and Libraries

| Technology | Purpose |
|---|---|
| Python | Programming language |
| Pandas | Data manipulation |
| Scikit-learn | Model development and evaluation |
| Matplotlib | Data visualisation |
| Seaborn | Statistical visualisation |
| Joblib | Model persistence |
| Streamlit | Web application development |

## 10. Project Structure

```text
credit-card-default-prediction/
│
├── app.py
├── train_model.py
├── requirements.txt
├── README.md
├── .gitignore
│
├── models/
│   └── logistic_regression_model.pkl
│
└── dataset/
    ├── credit_card_clients.xls
    ├── credit_card_clients_cleaned.xlsx
    └── input_template.csv
```

## 11. Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR_USERNAME/credit-card-default-prediction.git
```

### Step 2: Navigate to the Project Directory

```bash
cd credit-card-default-prediction
```

### Step 3: Create a Virtual Environment (Optional)

```bash
python -m venv .venv
```

Activate the environment:

**Windows:**
```bash
.venv\Scripts\activate
```

### Step 4: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 5: Run the Streamlit Application

```bash
streamlit run app.py
```

The application will open in your default web browser.

### Step 6: Retrain the Model (Optional)

To train the model again using the cleaned dataset:

```bash
python train_model.py
```

The newly trained model will be saved in the `models` folder.

## 12. Limitations

- The model is trained using historical credit card customer data from Taiwan.
- The model's ability to identify actual defaulters is limited by its relatively low default-class recall.
- Predictions are based on the patterns learned from the available dataset and may not generalise to other customer populations.
- The application is developed for academic and educational purposes and should not be treated as a substitute for professional credit risk assessment.

## 13. Author

**Naveed Ahmed Khatri**

Master of Data Science and Analytics  
Universiti Teknikal Malaysia Melaka (UTeM)

## 14. Acknowledgements

Special acknowledgement to I-Cheng Yeh and the UCI Machine Learning Repository for providing the Default of Credit Card Clients dataset.
