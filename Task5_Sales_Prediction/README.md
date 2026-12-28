```markdown
# Sales Prediction Using Machine Learning

![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg) 
![Scikit-Learn](https://img.shields.io/badge/Library-Scikit--Learn-orange.svg) 
![Model](https://img.shields.io/badge/Best%20Model-Polynomial%20Regression-brightgreen.svg)

An end-to-end machine learning project designed to analyze the impact of different advertising mediums (TV, Radio, and Newspaper) on product sales and build a highly accurate predictive engine.

---

## 📌 Table of Contents
1. [Project Overview](#-project-overview)
2. [Dataset Description](#-dataset-description)
3. [Exploratory Data Analysis (EDA)](#-exploratory-data-analysis-eda)
4. [Model Development & Comparison](#-model-development--comparison)
5. [Key Insights & Business Recommendations](#-key-insights--business-recommendations)
6. [How to Use the Prediction Engine](#-how-to-use-the-prediction-engine)
7. [Dependencies](#-dependencies)

---

## 🔍 Project Overview
Businesses frequently allocate substantial budgets to various marketing channels to drive sales. This project provides a quantitative, data-driven approach to estimate sales volumes based on advertising spend. By utilizing state-of-the-art regression pipelines, we assist marketing teams in optimizing their budget allocation for maximum Return on Investment (ROI).

---

## 📊 Dataset Description
The dataset used is the classic **Advertising dataset**, consisting of 200 observation records.
* **TV**: Advertising budgets spent on TV (in thousands of dollars).
* **Radio**: Advertising budgets spent on Radio (in thousands of dollars).
* **Newspaper**: Advertising budgets spent on Newspaper (in thousands of dollars).
* **Sales (Target)**: Sales of a single product (in thousands of units).

---

## 📈 Exploratory Data Analysis (EDA)
Our detailed visual and statistical analysis highlighted the following relationships:
* **TV vs. Sales**: Showed the strongest positive linear correlation ($r \approx 0.78$), suggesting it is the primary driver of product sales.
* **Radio vs. Sales**: Exhibited a moderate-to-strong positive correlation ($r \approx 0.58$).
* **Newspaper vs. Sales**: Showed a very weak correlation ($r \approx 0.23$), signaling potential inefficiencies in newspaper marketing spend.

---

## 🤖 Model Development & Comparison
Three regression approaches were trained and compared on an 80/20 train/test split:

| Model | Mean Absolute Error (MAE) | Root Mean Squared Error (RMSE) | R-squared ($R^2$) |
| :--- | :---: | :---: | :---: |
| **Linear Regression (Baseline)** | 1.4608 | 1.7816 | 89.94% |
| **Random Forest Regressor** | 0.6201 | 0.7686 | 98.13% |
| **Polynomial Regression (Degree 2)** | **0.5262** | **0.6426** | **98.69%** |

### 🏆 Winner: **Polynomial Regression (Degree 2)**
By capturing non-linear interactions between channels (e.g., how TV and Radio synergistic budgets multiply impact), the Polynomial Regression model achieved a stunning **98.69% variance explanation** on unseen test data.

---

## 💡 Key Insights & Business Recommendations
1. **Synergy Drives Sales**: The optimal performance of the Polynomial Regression model proves that advertising channels do not act in isolation. Simultaneous investments in TV and Radio yield an exponential positive interaction.
2. **De-prioritize Newspaper**: Newspaper spend has minimal statistical correlation with Sales. We recommend reallocating a significant portion of the newspaper budget to TV or Radio campaigns.

---

## 🚀 How to Use the Prediction Engine
The finalized model is saved locally as `best_sales_model.pkl`.
You can perform ad-hoc predictions using the `predict_sales` function found inside this notebook:

```python
# Syntax
predict_sales(tv_budget=200.0, radio_budget=40.0, newspaper_budget=10.0)
```

---

## 🛠️ Dependencies
* Python 3.x
* Pandas
* NumPy
* Scikit-Learn
* Matplotlib / Seaborn
* Joblib
```
