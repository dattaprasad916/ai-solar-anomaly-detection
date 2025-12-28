# AI-Based Solar Power Anomaly Detection

## 🔍 Overview
This project implements an advanced AI-driven anomaly detection system for solar power generation data.  
It combines classical machine learning, deep learning autoencoders, and LSTM-based time-series models to identify abnormal operational behavior and support predictive maintenance.

The system is designed for real-world solar datasets and includes persistence-based anomaly validation to suppress transient noise and highlight sustained faults.

---

## 🧠 Models Used
- Isolation Forest – global statistical anomalies  
- Local Outlier Factor (LOF) – local pattern deviations  
- Dense Autoencoder – reconstruction-based anomaly detection  
- LSTM Autoencoder – temporal behavior anomaly detection  
- Persistence Logic – sustained anomaly confirmation  

---

## ⚙️ Key Features
- Advanced feature engineering (rolling statistics, efficiency ratios)
- Ensemble ML + Deep Learning architecture
- Time-series modeling with LSTM
- Persistence-based noise suppression
- Comparative visualization of anomaly detectors
- Modular and scalable pipeline design

---

## 📊 Dataset
- ~68,000 solar power generation records  
- Features include:
  - DATE_TIME
  - DC_POWER
  - AC_POWER
  - DAILY_YIELD
  - TOTAL_YIELD

> Note: Dataset is not included in the repository.

---

## 🛠️ Tech Stack
- Python
- Pandas, NumPy
- Scikit-learn
- TensorFlow / Keras
- Matplotlib

---

## 📈 Results
- Classical ML models detected ~1.3K anomalies
- Deep learning models captured distributional and temporal drift
- Persistence logic reduced false positives and highlighted sustained abnormal behavior

---

## 🚀 How to Run

```bash
pip install -r requirements.txt
python main.py


## 📂 Project Structure
solar-anomaly-detection/
│
├── main.py
├── README.md
├── requirements.txt
├── .gitignore
├── src/
│   ├── load_data.py
│   ├── preprocess.py
│   ├── anomaly_model.py
│   ├── autoencoder.py
│   ├── lstm_autoencoder.py
│   ├── visualize.py
│   └── __init__.py

## 🔮 Future Scope

Real-time streaming data integration

Dashboard visualization (Streamlit / Dash)

Explainable AI for fault attribution

Automated alert and retraining pipelines

##👤 Author

Dattaprasad Thakur
B.E. Artificial Intelligence & Data Science