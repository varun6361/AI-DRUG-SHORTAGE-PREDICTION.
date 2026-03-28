AI-Powered Drug Shortage Prediction System

Overview
The AI-Powered Drug Shortage Prediction System is a machine learning-based solution designed to predict potential drug shortages in the pharmaceutical supply chain. By analyzing historical demand, supply trends, and external factors, the system helps stakeholders take proactive measures to avoid shortages.

Features

Predicts drug shortages using ML/DL models
Analyzes supply-demand patterns
Uses advanced models like LSTM, XGBoost, and BioBERT
Provides early warning signals for shortages
Handles multiple drug categories simultaneously

Project Architecture
Data Collection → Data Preprocessing → Feature Engineering → Model Training → Prediction → Visualization

Dataset

Historical drug sales data
Supply chain records
External factors (seasonal trends, health reports, policy changes)

Sample Drug Categories:
M01AB, M01AE, N02BA, N02BE, N05B, N05C, R03, R06

Technologies Used

Python
Pandas and NumPy
Scikit-learn
XGBoost
TensorFlow / Keras (for LSTM)
Transformers (BioBERT)
Matplotlib / Seaborn

Models Used

XGBoost
Handles structured tabular data efficiently and provides high accuracy for classification problems.
LSTM
Captures time-series patterns and is useful for demand forecasting.
BioBERT
Processes medical text data and extracts insights from reports and news.

Installation

Clone the repository:
git clone https://github.com/your-username/drug-shortage-prediction.git

Navigate to project folder:
cd drug-shortage-prediction

Install dependencies:
pip install -r requirements.txt

Usage

Train models:
python train_model.py

Run prediction:
python predict.py

Output

Shortage Prediction (Yes/No)
Probability Score
Performance Metrics: Accuracy, Precision, Recall, ROC Curve, Confusion Matrix

Example Workflow

Load dataset
Preprocess data
Train models for each drug
Evaluate performance
Predict future shortages

Evaluation Metrics

Accuracy
Precision and Recall
F1 Score
ROC-AUC Curve

Applications

Pharmaceutical companies
Hospitals and pharmacies
Government health agencies
Supply chain management

Limitations

Depends on data quality
External factors may affect accuracy
Requires periodic retraining

Future Enhancements

Real-time prediction dashboard
Integration with IoT supply systems
Advanced deep learning models
API deployment

Author
Varun R
B.Tech CSE (Data Science)
