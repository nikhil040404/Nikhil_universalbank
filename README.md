# 🏦 Universal Bank – Personal Loan Analytics Dashboard

An end-to-end analytics Streamlit app covering **Descriptive**, **Diagnostic**, **Predictive**, and **Prescriptive** analytics on the Universal Bank dataset.

## 🚀 Live App
> Deploy to Streamlit Cloud in minutes — see setup below.

---

## 📊 Features

| Module | What it does |
|--------|-------------|
| **Descriptive** | KPIs, distributions, segment breakdowns, correlation heatmap |
| **Diagnostic** | Why customers accept loans — income bands, CD account analysis, key drivers |
| **Predictive** | 6 classifiers compared (Accuracy, Precision, Recall, F1, AUC-ROC) + live predictor |
| **Prescriptive** | Cross-sell opportunities, revenue sizing ($M), campaign action playbook |

## 🤖 Models Compared
- Logistic Regression
- Decision Tree
- **Random Forest** ← typically wins
- **Gradient Boosting** ← strong competitor
- K-Nearest Neighbors
- Naïve Bayes

## 💡 Cross-Sell Opportunities Identified
1. **CD Account Holders → Personal Loan** (primary opportunity)
2. High CC Spenders → Personal Loan consolidation
3. Graduate + Mortgage holders → Education/Home improvement loan
4. Online banking + High income → Digital pre-approval

---

## 🛠️ Local Setup

```bash
git clone https://github.com/YOUR_USERNAME/universalbank-analytics.git
cd universalbank-analytics
pip install -r requirements.txt
streamlit run app.py
```

## ☁️ Deploy to Streamlit Cloud

1. Push this repo to GitHub
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Click **New app** → select your repo → set `app.py` as the main file
4. Click **Deploy** 🎉

> Make sure `UniversalBank.csv` is in the repo root alongside `app.py`.

---

## 📁 File Structure

```
universalbank-analytics/
├── app.py               ← Main Streamlit application
├── UniversalBank.csv    ← Dataset
├── requirements.txt     ← Python dependencies
└── README.md
```

## 📌 Data Dictionary

| Column | Description |
|--------|-------------|
| Age | Customer age (years) |
| Experience | Years of professional experience |
| Income | Annual income ($000) |
| Family | Family size |
| CCAvg | Avg monthly credit card spend ($000) |
| Education | 1=Undergrad, 2=Graduate, 3=Advanced |
| Mortgage | Mortgage value ($000) |
| Personal Loan | **Target** — accepted loan offer? |
| Securities Account | Has securities account |
| CD Account | Has certificate of deposit account |
| Online | Uses internet banking |
| CreditCard | Uses bank's credit card |
