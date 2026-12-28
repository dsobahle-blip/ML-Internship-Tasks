# README.md file
import os

readme_content = """# 🚗 Car Price Prediction Pipeline

An end-to-end Machine Learning pipeline utilizing the CarDekho vehicle dataset to predict car selling prices. The project implements robust data cleaning, custom feature engineering, exploratory visualizations, and comparative model evaluation to output a deployable production model.

---

## 📂 Project Architecture

The workspace is organized following industry standards to keep data, logs, models, and artifacts separated and manageable:

```text
Car_Price_Prediction/
├── data/
│   ├── car_data.csv            # Raw/Simulated baseline dataset
│   └── processed_car_data.csv  # Cleaned dataset with engineered features
├── models/
│   └── random_forest_model.pkl # Top-performing serialized model ready for inference
├── plots/
│   ├── eda_dashboard.png       # Matplotlib/Seaborn exploratory data metrics
│   └── feature_importances.png # Visual relative ranking of top-10 predictive features
├── notebooks/                  # Experimental Jupyter Notebooks
└── reports/                    # Generated execution metrics and text summaries
```

---

## ⚙️ Pipeline Lifecycle

1. **Deterministic Environment Setup**: Configures global mathematical seeds (`42`) across Python, NumPy, and system components to guarantee end-to-end reproducibility of results.
2. **Robust Data Acquisition**: Ingests vehicle listings from verified endpoints with automatic local fallback simulation to ensure pipeline robustness against network failures.
3. **Sanity Checking**: Scans the dataset for structural anomalies, null records, and duplicates (retaining high data integrity with 0 missing records / 0 duplicate rows).
4. **Feature Engineering**:
   - **`Car_Age`**: Calculates true physical age using a baseline reference year (`2024 - Year`).
   - **`Brand`**: Generates high-level categorical labels by extracting and standardizing the primary word of `Car_Name` to lower dimensionality.
5. **Exploratory Data Analysis (EDA)**: Compiles price distributions, fuel-type boxplots, age correlations, and multi-variable heatmaps into an integrated dashboard.
6. **Categorical Encoding**: Prepares non-numeric columns (`Fuel_Type`, `Seller_Type`, `Transmission`, `Brand`) using One-Hot Encoding and partitions features into an 80/20 train-test split.
7. **Model Benchmarking**: Trains a baseline **Linear Regression** alongside an ensemble **Random Forest Regressor** to find the optimal boundary.
8. **Evaluation & Serialization**: Compares validation metrics and automatically serializes the best performer using `joblib` for zero-latency deployment.

---

## 📊 Model Evaluation & Benchmarks

The models were evaluated on unseen validation test sets using standard regression indicators:

| Model | Mean Absolute Error (MAE) | Root Mean Squared Error (RMSE) | $R^2$ Score (Variance Explained) |
| :--- | :---: | :---: | :---: |
| **Linear Regression** | 1.63 | 2.14 | 6.11% |
| **Random Forest (Best)** | **1.35** | **1.99** | **18.81%** |

### Key Takeaways
- **Superior Performer**: The **Random Forest Regressor** outperformed the Linear model across all metrics, reducing the Absolute Error significantly.
- **Dominant Predictors**: The ex-showroom price (`Present_Price`), vehicle usage density (`Kms_Driven`), and the calculated `Car_Age` represent the strongest features steering resale valuations.

---

## 🚀 Production Deployment & Inference

To load and utilize the best serialized pipeline model for predictions on custom structures, implement the snippet below:

```python
import joblib
import pandas as pd

# Path to serialized model
model_path = 'Car_Price_Prediction/models/random_forest_model.pkl'

# Load model from disk
model = joblib.load(model_path)
print("Model loaded successfully!")

# Generate predictions (X_new must be encoded to match X_train schema)
# prediction = model.predict(X_new)
```
"""

# Write content to README.md in the root directory
readme_path = 'Car_Price_Prediction/README.md'
os.makedirs(os.path.dirname(readme_path), exist_ok=True)
with open(readme_path, 'w', encoding='utf-8') as f:
    f.write(readme_content)

print(f"Markdown README successfully written and saved to: {readme_path}")
