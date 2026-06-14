import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings

warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# 1. CREATE SAMPLE DATASET (symptoms → disease)
# ─────────────────────────────────────────────
data = {
    'fever': [1, 1, 0, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0],
    'cough': [1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 1, 0, 1, 0, 1],
    'fatigue': [1, 1, 1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 1, 0, 1, 1, 1, 0, 0, 1],
    'headache': [0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1],
    'chest_pain': [0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 1, 0],
    'shortness_breath': [0, 0, 0, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 0, 0, 0, 0, 0],
    'nausea': [1, 0, 0, 1, 0, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0],
    'body_ache': [1, 1, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 0, 1, 0, 0, 0, 1],
    'disease': [
        'Flu', 'Flu', 'Common Cold', 'Migraine', 'Common Cold',
        'Pneumonia', 'Typhoid', 'Heart Disease', 'Flu', 'Flu',
        'Common Cold', 'Pneumonia', 'Typhoid', 'Migraine', 'Heart Disease',
        'Flu', 'Typhoid', 'Common Cold', 'Heart Disease', 'Common Cold'
    ]
}

df = pd.DataFrame(data)

print("=" * 50)
print("       DISEASE PREDICTION SYSTEM")
print("=" * 50)
print(f"\nDataset Shape: {df.shape}")
print(f"\nDisease Distribution:\n{df['disease'].value_counts()}")
print(f"\nFirst 5 rows:\n{df.head()}")

# ─────────────────────────────────────────────
# 2. PREPROCESSING
# ─────────────────────────────────────────────
X = df.drop('disease', axis=1)  # Features (symptoms)
y = df['disease']  # Target (disease)

# Encode labels
le = LabelEncoder()
y_encoded = le.fit_transform(y)

print(f"\nDisease Classes: {list(le.classes_)}")

# Train/Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y_encoded, test_size=0.2, random_state=42
)
print(f"\nTraining samples: {len(X_train)}")
print(f"Testing samples:  {len(X_test)}")

# ─────────────────────────────────────────────
# 3. TRAIN THE MODEL
# ─────────────────────────────────────────────
print("\n[Training Random Forest Model...]")

model = RandomForestClassifier(
    n_estimators=100,
    random_state=42,
    max_depth=5
)
model.fit(X_train, y_train)

print("✓ Model trained successfully!")

# ─────────────────────────────────────────────
# 4. EVALUATE
# ─────────────────────────────────────────────
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)

print(f"\n{'=' * 50}")
print(f"  MODEL ACCURACY: {accuracy * 100:.2f}%")
print(f"{'=' * 50}")
print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=le.classes_, labels=np.unique(y_test)))

# ─────────────────────────────────────────────
# 5. FEATURE IMPORTANCE CHART
# ─────────────────────────────────────────────
feature_names = X.columns.tolist()
importances = model.feature_importances_

plt.figure(figsize=(10, 5))
sns.barplot(x=importances, y=feature_names, palette='viridis')
plt.title("Feature Importance (Which symptoms matter most?)", fontsize=14)
plt.xlabel("Importance Score")
plt.ylabel("Symptom")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.show()
print("\n✓ Feature importance chart saved as 'feature_importance.png'")

# ─────────────────────────────────────────────
# 6. CONFUSION MATRIX
# ─────────────────────────────────────────────
if len(y_test) > 0:
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title("Confusion Matrix")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig("confusion_matrix.png")
    plt.show()

# ─────────────────────────────────────────────
# 7. SAVE THE MODEL
# ─────────────────────────────────────────────
joblib.dump(model, 'disease_model.pkl')
joblib.dump(le, 'label_encoder.pkl')
print("\n✓ Model saved as 'disease_model.pkl'")


# ─────────────────────────────────────────────
# 8. PREDICT FUNCTION
# ─────────────────────────────────────────────
def predict_disease(fever, cough, fatigue, headache,
                    chest_pain, shortness_breath, nausea, body_ache):
    """
    Pass 1 (yes) or 0 (no) for each symptom.
    Returns predicted disease and confidence %.
    """
    symptoms = np.array([[fever, cough, fatigue, headache,
                          chest_pain, shortness_breath, nausea, body_ache]])

    pred = model.predict(symptoms)
    proba = model.predict_proba(symptoms)
    confidence = round(max(proba[0]) * 100, 2)
    disease_name = le.inverse_transform(pred)[0]

    return disease_name, confidence


# ─────────────────────────────────────────────
# 9. TEST WITH SAMPLE CASES
# ─────────────────────────────────────────────
print("\n" + "=" * 50)
print("        SAMPLE PREDICTIONS")
print("=" * 50)

test_cases = [
    # fever, cough, fatigue, headache, chest_pain, short_breath, nausea, body_ache
    (1, 1, 1, 0, 0, 0, 1, 1, "Flu-like symptoms"),
    (0, 0, 0, 1, 1, 1, 0, 0, "Chest/Heart symptoms"),
    (0, 1, 0, 1, 0, 0, 0, 0, "Cold/Headache symptoms"),
    (1, 0, 1, 0, 0, 0, 1, 0, "Fatigue + Fever"),
]

for *symptoms, label in test_cases:
    disease, confidence = predict_disease(*symptoms)
    print(f"\n Symptoms: {label}")
    print(f"  → Predicted: {disease} (Confidence: {confidence}%)")

print("\n" + "=" * 50)
print("  Run app.py for interactive predictions!")
print("=" * 50)
