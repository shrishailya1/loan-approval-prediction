# Loan Approval Prediction System

## Overview

This project is a Machine Learning-based Loan Approval Prediction System that predicts whether a loan application is likely to be approved based on applicant information such as income, loan amount, credit history, and other demographic details.

The project demonstrates the complete machine learning workflow including:

* Data preprocessing
* Missing value handling
* Feature encoding
* Model training using XGBoost
* Model evaluation
* Deployment using Streamlit

---

## Features

* Predict loan approval status in real-time
* Interactive web application using Streamlit
* Automated data preprocessing pipeline
* Machine learning model trained using XGBoost
* User-friendly interface for entering applicant details

---

## Tech Stack

### Programming Language

* Python

### Machine Learning

* Scikit-Learn
* XGBoost

### Data Processing

* Pandas
* NumPy

### Deployment

* Streamlit

### Model Persistence

* Joblib

---

## Dataset

The project uses the Loan Prediction Dataset containing applicant demographic and financial information.

Target Variable:

* Loan_Status

  * Y = Approved
  * N = Rejected

Features include:

* Gender
* Married
* Dependents
* Education
* Self Employed
* Applicant Income
* Coapplicant Income
* Loan Amount
* Loan Amount Term
* Credit History
* Property Area

---

## Project Structure

```text
ML PROJECT
│
├── data
│   └── train.csv
│
├── models
│   ├── loan_model.pkl
│   └── encoders.pkl
│
├── app.py
├── train.py
├── requirements.txt
└── README.md
```

---

## Installation

### Clone Repository

```bash
git clone https://github.com/shrishailya1/loan-approval-prediction.git

cd loan-approval-prediction
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

Linux/Mac:

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Train the Model

```bash
python train.py
```

Output:

```text
Model saved successfully!
```

Saved files:

```text
models/loan_model.pkl
models/encoders.pkl
```

---

## Run the Application

```bash
streamlit run app.py
```

Open:

```text
http://localhost:8501
```

---

## Model Performance

Model Used:

* XGBoost Classifier

Evaluation Metrics:

* Accuracy
* Precision
* Recall
* F1 Score

Current model achieves approximately 80%+ accuracy on the validation dataset.

---

## Future Improvements

* SHAP Explainable AI Integration
* ROC-AUC Visualization
* Confusion Matrix Dashboard
* Feature Importance Visualization
* Hyperparameter Optimization
* Cloud Deployment

---

## Author

Shrishailya Patil

* LinkedIn: https://linkedin.com/in/shrishailya-patil
* GitHub: https://github.com/shrishailya1
