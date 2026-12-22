
# ✈️ Airline Passenger Satisfaction Prediction using ANN

<img width="1280" height="420" alt="image" src="https://github.com/user-attachments/assets/2ee9ccf4-44ac-4fde-909b-acfabbd0f92b" />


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

<img width="1280" height="720" alt="image" src="https://github.com/user-attachments/assets/b8a943c8-9a77-459a-9f66-f4e4f2e879ef" />


Random Forest reached 96.2% validation accuracy, close to the ANN.

## 💡 Key Insights (training data)
- 43.3% of passengers are satisfied.
- Business class: 69% satisfied, Eco Plus: 25%, Eco: 19%.
- Business travellers: 58% satisfied, personal travellers: 10%.
- Loyal customers: 48% satisfied, disloyal customers: 24%.
- Online boarding, inflight entertainment, seat comfort and on-board service are the ratings most linked to satisfaction.

## 🧠 ANN Architectures
| Model | Layers (hidden) | Settings |
|---|---|---|
| ANN 1 | 16 | ReLU, Adam |
| ANN 2 | 64, 32 | ReLU, Adam |
| ANN 3 | 128, 64 | ReLU, Batch Normalization, Dropout 0.3, L2, Adam |
| ANN 4 | 64, 32 | tanh, RMSprop |
| ANN 5 | 128, 64, 32 | ReLU, Dropout 0.2, Adam (0.0005), batch 128 |

All use a **sigmoid** output, **binary crossentropy** loss and **Early Stopping**.

## 📖 Metrics Explained
- **Accuracy:** share of all predictions that are correct.
- **Precision:** of those predicted satisfied, how many really are.
- **Recall:** of the really satisfied, how many were found.
- **F1 Score:** balance of precision and recall.
- **ROC-AUC:** how well the model separates the two groups.

## 💼 Business Use
The airline can focus on online boarding, entertainment and seat comfort, and study why Eco and personal travellers are less satisfied. These are links in the data, not proof of cause.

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
**Anitha** |
[GitHub](https://github.com/Anitha123-allam) |
[Linkedin](https://www.linkedin.com/in/allam-anitha-700637291) |
[Deployement Link](https://airlinepassengersatisfaction-d7a7pzmtzazzigzuahappwn.streamlit.app/)


