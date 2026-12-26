
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score
)

# ==========================================
# 1. LOAD DATASET
# ==========================================

df = pd.read_excel("dataset/credit_card_clients.xls", header=1)

print("Dataset loaded successfully!")
print("Dataset shape:", df.shape)


# ==========================================
# 2. SELECT FEATURES AND TARGET
# ==========================================

# Remove ID because it is only a customer identifier
X = df.drop(columns=["ID", "default payment next month"])

# Target variable
y = df["default payment next month"]


# ==========================================
# 3. SPLIT TRAINING AND TESTING DATA
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))


# ==========================================
# 4. BUILD LOGISTIC REGRESSION MODEL
# ==========================================

model = Pipeline([
    ("scaler", StandardScaler()),
    ("logistic_regression", LogisticRegression(max_iter=1000))
])


# ==========================================
# 5. TRAIN MODEL
# ==========================================

model.fit(X_train, y_train)

print("\nModel training completed!")


# ==========================================
# 6. EVALUATE MODEL
# ==========================================

y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

print("\n========== MODEL EVALUATION ==========")

print("\nAccuracy:", round(accuracy_score(y_test, y_pred), 4))

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["No Default", "Default"]
))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nROC-AUC Score:", round(roc_auc_score(y_test, y_prob), 4))


# ==========================================
# 7. SAVE TRAINED MODEL
# ==========================================

joblib.dump(model, "models/logistic_regression_model.pkl")

print("\nModel saved successfully!")
print("Location: models/logistic_regression_model.pkl")
