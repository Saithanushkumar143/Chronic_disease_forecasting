# 🫀 Chronic Disease Forecasting System — v4.0

A sleek, AI-powered healthcare analytics platform built with **Streamlit** that enables data-driven insights, forecasting, and clinical decision support for chronic diseases.

Because apparently spreadsheets alone weren’t chaotic enough, someone decided to add machine learning, forecasting, and AI assistants into the mix. And somehow… it works.

---

## 🚀 Overview

The **Chronic Disease Forecasting System** is an interactive web application designed to:

* Analyze patient datasets
* Predict disease risks using ML models
* Forecast disease prevalence trends
* Generate AI-driven clinical insights
* Export professional analytics reports

It blends **data science, healthcare analytics, and AI** into a single dashboard so you can pretend to be a data scientist, clinician, and strategist all at once.

---

## ✨ Key Features

### 📊 Dashboard Analytics

* Population health overview
* Disease prevalence visualization
* Risk distribution analysis
* Correlation heatmaps
* Regional and BMI-based insights

### 📈 Forecasting

* Time-series forecasting (Prophet or fallback model)
* Predict future disease prevalence (3–24 months)
* Confidence intervals for projections

### 🤖 Machine Learning Models

* Gradient Boosting
* Random Forest
* Ridge Regression
* Performance metrics:

  * MAE
  * RMSE
  * R² Score
  * Cross-validation

### 👤 Patient Risk Assessment

* Individual risk scoring system
* Predict potential conditions:

  * Diabetes
  * Hypertension
  * Cardiovascular Disease
  * CKD, COPD, Asthma
* Visual risk gauge + classification

### 💬 AI Clinical Assistant

* Powered by **Groq (LLaMA 3.3 70B)**
* Provides:

  * Risk analysis
  * Recommendations
  * Lifestyle suggestions
  * Prognosis insights

### 📄 Report Generation

* Download PDF reports (via ReportLab)
* Export filtered datasets:

  * CSV
  * JSON

---

## 🧰 Tech Stack

* **Frontend/UI**: Streamlit
* **Data Processing**: Pandas, NumPy
* **Visualization**: Plotly
* **Machine Learning**: scikit-learn
* **Forecasting**: Prophet (optional)
* **AI Integration**: Groq API (LLaMA 3.3)
* **Report Generation**: ReportLab

---

## 📂 Dataset Requirements

Your dataset must include the following columns:

```
Patient_ID, Age, Gender, BMI, HbA1c,
Systolic_BP, Diastolic_BP, Cholesterol,
Glucose, Creatinine, Smoking, Exercise,
Family_History, Region, Risk_Score,
Risk_Category,
Diabetes, Hypertension, Cardiovascular,
Chronic_Kidney, COPD, Asthma
```

A template file is available directly in the app sidebar.

---

## ⚙️ Installation

### 1. Clone the Repository

```bash
git clone https://github.com/your-repo/chronic-disease-forecasting.git
cd chronic-disease-forecasting
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. (Optional) Install Additional Libraries

```bash
pip install prophet groq reportlab
```

---

## ▶️ Running the App

```bash
streamlit run app.py
```

Then open your browser at:

```
http://localhost:8501
```

---

## 🔑 API Configuration

The app uses an **inbuilt Groq API key**.

If you prefer your own:

1. Replace the key in the script:

```python
INBUILT_GROQ_KEY = "your_api_key_here"
```

---

## 📊 Workflow

1. Upload dataset (CSV/Excel)
2. Apply filters (region, age, risk)
3. Explore dashboard insights
4. Train ML models
5. Run forecasts
6. Analyze individual patient risk
7. Generate AI insights
8. Export reports

---

## ⚠️ Limitations

* Requires clean and structured data
* Forecasting accuracy depends on data quality
* ML models need sufficient samples (≥20 rows)
* AI responses are informative, not authoritative

---

## 🛡️ Disclaimer

This system is:

> **NOT a substitute for professional medical advice**

It is designed strictly for:

* Educational purposes
* Research
* Decision support

So don’t go diagnosing your entire family after uploading one Excel sheet.

---

## 🧠 Future Enhancements

* Real-time hospital integration
* Deep learning models
* Multi-language support
* Wearable device data integration
* Explainable AI (XAI) modules
