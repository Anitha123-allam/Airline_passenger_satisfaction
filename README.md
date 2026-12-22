# Airline Passenger Satisfaction Prediction (ANN)
Predicts whether a passenger is satisfied. Dataset: Kaggle "Airline Passenger Satisfaction".
# ✈️ Airline Passenger Satisfaction Prediction using ANN

Predicts whether an airline passenger is **satisfied** or **neutral/dissatisfied**, using an Artificial Neural Network and a Streamlit web app.

## 📌 Problem Statement
Airlines want to know which services affect customer satisfaction. This is a **binary classification** problem.

## 📊 Dataset
Kaggle "Airline Passenger Satisfaction": 103904 training rows and 25976 test rows. It includes passenger details, travel class, flight distance, 14 service ratings and delays.

## 🛠️ Tools
Python, Pandas, Matplotlib, Seaborn, Scikit-learn, TensorFlow/Keras, Streamlit

## 🔄 Project Steps
1. Exploratory data analysis (6 graphs)
2. Cleaning: missing values, duplicates and outliers
3. Encoding, feature engineering (`total_delay`, `avg_rating`) and feature selection
4. Train, validation and test split, then scaling
5. ML models: Logistic Regression, Decision Tree, Random Forest
6. 5 ANN models with tuning (layers, activation, optimizer, learning rate, batch size, Dropout, L2, Batch Normalization, Early Stopping)
7. Final testing and Streamlit app

## 🏆 Results (test data)
| Metric | ANN 1 (baseline) | ANN 3 (final) |
|---|---|---|
| Accuracy | 94.7% | **96.3%** |
| Precision | 95.1% | **97.3%** |
| Recall | 92.7% | **94.1%** |
| F1 Score | 93.9% | **95.7%** |
| ROC-AUC | 0.989 | **0.995** |

Random Forest reached 96.2% validation accuracy, close to the ANN.

## 📁 Files
| File | Use |
|---|---|
| `airline.ipynb` | full code with explanation |
| `app.py` | Streamlit app |
| `ann.keras` | trained model |
| `prep.joblib` | scaler and preprocessing values |
| `train.csv`, `test.csv` | dataset |
| `requirements.txt` | libraries |

## ▶️ How to Run
```bash
git clone <your-repository-link>
cd <repository-folder>
pip install -r requirements.txt
streamlit run app.py
```

## 🚀 Future Scope
Keras Tuner, SHAP explanations and cloud deployment.

## 👩‍💻 Author
**Anitha** | [GitHub](https://github.com/Anitha123-allam)
Data copy from: https://github.com/BerattCelikk/Airline-Passenger-Satisfaction-Prediction
