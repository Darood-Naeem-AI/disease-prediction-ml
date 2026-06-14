import joblib
import numpy as np

# Load saved model
model = joblib.load('disease_model.pkl')
le = joblib.load('label_encoder.pkl')

symptoms_list = [
    'fever', 'cough', 'fatigue', 'headache',
    'chest_pain', 'shortness_breath', 'nausea', 'body_ache'
]

def get_prediction(symptom_values):
    arr = np.array([symptom_values])
    pred = model.predict(arr)
    proba = model.predict_proba(arr)
    confidence = round(max(proba[0]) * 100, 2)
    return le.inverse_transform(pred)[0], confidence

def main():
    print("\n" + "="*45)
    print("   🏥 DISEASE PREDICTION SYSTEM")
    print("="*45)
    print("Answer each symptom: type 1 (Yes) or 0 (No)\n")

    values = []
    for symptom in symptoms_list:
        while True:
            try:
                val = int(input(f"  Do you have {symptom.replace('_', ' ')}? (1/0): "))
                if val in [0, 1]:
                    values.append(val)
                    break
                else:
                    print("  Please enter 1 or 0 only.")
            except ValueError:
                print("  Invalid input. Enter 1 or 0.")

    disease, confidence = get_prediction(values)

    print("\n" + "="*45)
    print(f"  PREDICTED DISEASE : {disease}")
    print(f"  CONFIDENCE        : {confidence}%")
    print("="*45)
    print("\n⚠️  This is an ML prediction, not a medical diagnosis.")
    print("   Please consult a real doctor for medical advice.\n")

    again = input("Predict again? (y/n): ")
    if again.lower() == 'y':
        main()

if __name__ == "__main__":
    main()