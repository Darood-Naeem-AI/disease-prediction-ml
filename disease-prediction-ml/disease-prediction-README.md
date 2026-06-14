# Disease Prediction using Machine Learning

A machine learning system that predicts diseases based on user-input symptoms. The model combines multiple classifiers (SVM, Naive Bayes, Random Forest) and uses majority voting for the final prediction.

## 🚀 Features

- Predicts disease based on a list of symptoms
- Handles class imbalance using Random Oversampling
- Combines predictions from 3 different ML models for higher accuracy
- Visualizes model performance with confusion matrices
- Simple function-based interface for predictions

## 🛠️ Tech Stack

- **Python**
- **Pandas / NumPy** – data handling
- **Scikit-learn** – ML models (SVM, Naive Bayes, Random Forest, Decision Tree)
- **Imbalanced-learn** – handling imbalanced datasets
- **Matplotlib / Seaborn** – data visualization

## 📊 Dataset

The dataset contains symptoms as binary features (0/1) and the target column `disease`, representing the diagnosed condition.

> Dataset: `improved_disease_dataset.csv`

## ⚙️ How It Works

1. Data is loaded and the target column is label-encoded.
2. Class imbalance is fixed using `RandomOverSampler`.
3. Three models are trained: **SVM**, **Naive Bayes**, and **Random Forest**.
4. Each model's accuracy is evaluated using cross-validation and confusion matrices.
5. Final prediction is made using **majority voting** across all three models.

## 📦 Installation

```bash
git clone https://github.com/yourusername/disease-prediction-ml.git
cd disease-prediction-ml
pip install -r requirements.txt
```

**requirements.txt**
```
numpy
pandas
scikit-learn
matplotlib
seaborn
imbalanced-learn
```

## ▶️ Usage

```python
from disease_prediction import predict_disease

result = predict_disease("skin_rash,fever,headache")
print(result)
```

**Example Output:**
```python
{
    "Random Forest Prediction": "Fungal infection",
    "Naive Bayes Prediction": "Fungal infection",
    "SVM Prediction": "Fungal infection",
    "Final Prediction": "Fungal infection"
}
```

## 📈 Results

All three models were evaluated using Stratified K-Fold cross-validation and confusion matrices, with the combined (voting) model providing the most reliable predictions.

## 🔮 Future Improvements

- Deploy as a web app (Streamlit/Flask)
- Add more diseases and symptoms to the dataset
- Build a UI for selecting symptoms via checkboxes

## 📄 License

This project is open source and available under the MIT License.
