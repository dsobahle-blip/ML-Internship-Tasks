# 📋 Unemployment Analysis in India — Project README

This project implements an advanced end-to-end Data Science pipeline to analyze, visualize, and model unemployment dynamics in India. Leveraging historical datasets, the project assesses regional disparities, uncovers chronological trends, evaluates the economic shock of the COVID-19 pandemic, and deploys machine learning and clustering techniques to extract actionable macroeconomic insights.

---

## 🛠️ Project Structure & Architecture

The pipeline covers 5 core phases of modern Data Science workflows:

```
├── 1. Ingestion & Validation  # Standardized uploads, format cleansing, schema mapping
├── 2. Data Wrangling          # Outlier controls, temporal engineering, pandemic markers
├── 3. Exploratory Analysis    # Heatmaps, regional distribution, time-series, anomaly isolation
├── 4. Statistical Tests       # Paired t-tests, effect sizes (Cohen's d) for Covid-19 shock
├── 5. Predictive Modeling     # Chronological split, Preprocessing pipeline, Linear Regression vs Random Forest
└── 6. Unsupervised Clustering # Regional profiles using standardized K-Means & silhouette optimization
```

---

## 📊 Data & Preprocessing Pipeline
- **Target Feature:** `Estimated Unemployment Rate (%)`
- **Predictors:** `Estimated Employed`, `Estimated Labour Participation Rate (%)`, `Region`, `Area`, `Month`, `Year`
- **Preprocessing Pipelines:**
  - **Numerical Features:** Imputed using **median** strategies and normalized via **StandardScaler**.
  - **Categorical Features:** Imputed using **most_frequent** strategies and encoded using **OneHotEncoder** handling unseen labels seamlessly.
- **Temporal Split:** Utilizes a strict chronological split ($80/20$ ratio based on dates) to preserve real-world forecasting settings and avoid target/lookahead leakage.

---

## 📈 Key Empirical Findings

### 1. The COVID-19 Shock
- **Hypothesis Testing:** A Relational paired t-test confirmed a **statistically significant** spike in regional unemployment rates post-March 2020 ($p < 0.05$).
- **Effect Size:** Cohen's $d \approx 0.90$, signifying an exceptionally strong macroeconomic disruption.
- **National Peak:** Average national unemployment rates reached historic highs over the April-May 2020 interval.

### 2. Machine Learning Performance
Both models were trained on past indicators and tested on the Covid-impacted period:
- **Linear Regression:** MAE: ~`12.87` | RMSE: ~`18.84` | $R^2$: ` -0.37 `
- **Random Forest Regressor:** MAE: ~`12.80` | RMSE: ~`18.68` | $R^2$: ` -0.34 `

*Note: The negative $R^2$ scores underline the extreme structural shift and volatility introduced during the COVID-19 outbreak, showing that traditional baseline patterns struggled to fully map the unprecedented economic shock.*

### 3. Regional Cohorts (K-Means Clustering)
We identified **5 distinct regional clusters** ($Score: 0.31$) using standardized metrics:
- **Cluster 0:** Moderate-to-high unemployment regions (e.g., Bihar, Delhi, Haryana).
- **Cluster 1:** Highly industrial, densely populated giants with high employment volumes (Maharashtra, Uttar Pradesh, West Bengal).
- **Cluster 2:** Highly resilient economies with low unemployment profiles (e.g., Gujarat, Assam).
- **Cluster 3:** High-unemployment outlier states (Tripura).
- **Cluster 4:** Standard baseline regional profiles (e.g., Kerala, Punjab, Tamil Nadu).

---

## 📦 Exportable Artifacts

The pipeline packages the following persistent assets directly into `Unemployment_Analysis_Project_Outputs.zip`:

| Filename | Description |
| :--- | :--- |
| `cleaned_unemployment_data.csv` | Cleaned and curated historical dataset. |
| `regional_clustering_results.csv` | Regional records coupled with assigned K-Means cluster IDs. |
| `cluster_profile.csv` | Statistical profiles (mean, min, max values) of the 5 clusters. |
| `model_predictions.csv` | Out-of-sample actual vs. predicted values. |
| `model_performance.csv` | Evaluated metrics (MAE, RMSE, $R^2$ scores) for both estimators. |
| `*.pkl` | Serialized training pipelines (Scalers, Models, Clusterers) using `joblib` for rapid inference pipelines. |
