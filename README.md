# Airline Passenger Satisfaction Prediction (ANN)
Predicts whether a passenger is satisfied. Dataset: Kaggle "Airline Passenger Satisfaction".

Steps: EDA, cleaning, encoding, feature engineering and selection, scaling, 3 ML models, 5 ANN models, tuning, test, Streamlit.

## Run
1. Put train.csv and test.csv in this folder.
2. pip install -r requirements.txt
3. Run all cells of airline.ipynb (creates ann.keras and prep.joblib).
4. streamlit run app.py

## Results (test data)
| Metric | ANN 1 (before tuning) | ANN 3 (final) |
|---|---|---|
| Accuracy | 0.947 | 0.963 |
| Precision | 0.951 | 0.973 |
| Recall | 0.927 | 0.941 |
| F1 | 0.939 | 0.957 |
| ROC-AUC | 0.989 | 0.995 |

Data copy from: https://github.com/BerattCelikk/Airline-Passenger-Satisfaction-Prediction
