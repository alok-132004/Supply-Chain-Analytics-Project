# 🚚 Supply Chain Late Delivery Prediction

Predicting and analyzing late deliveries in the DataCo global supply chain using EDA, business KPIs, and a machine learning classifier, deployed as an interactive Streamlit app.

## Overview

This project analyzes ~173K orders from the DataCo Supply Chain dataset to understand **why deliveries are late** and to **predict late delivery risk** before an order ships. It combines exploratory data analysis (profitability, bottlenecks, root causes, time-based trends) with a tuned Random Forest classifier, and ships the model behind a simple Streamlit prediction dashboard.

## Problem Statement

Late deliveries hurt customer satisfaction and erode order profitability. Over half of the orders in this dataset (~55%) are delivered late. The goal of this project is to:
- Quantify the scale and business impact (profit/loss) of late deliveries.
- Identify the shipping modes, regions, segments, and departments most prone to delays.
- Build a classification model that predicts, at order time, whether a shipment is likely to be late.
- Expose that model through a simple, usable dashboard for prediction.

## Dataset

**Source:** DataCo Global Supply Chain Dataset (`DataCoSupplyChainDataset.csv`, ~173K orders, 53 raw columns), with an accompanying data dictionary (`DescriptionDataCoSupplyChain.csv`).

Key fields used in the analysis and modeling include:
- `Type` – transaction type
- `Days for shipment (scheduled)` / `Days for shipping (real)` – planned vs. actual shipping days
- `Delivery Status` / `Late_delivery_risk` – target-related fields (order delivered late or not)
- `Category Name`, `Department Name` – product/store classification
- `Customer Segment` – Consumer, Corporate, Home Office
- `Order Region` – destination region of the order
- `Shipping Mode` – Standard Class, First Class, Second Class, Same Day
- `Order Profit Per Order`, `Sales` – profitability metrics

Columns containing PII (customer names, emails, passwords, addresses, zip codes, lat/long) and redundant/near-duplicate identifier columns were dropped during cleaning. Canceled shipments were excluded since they don't reflect real delivery performance.

## Tools and Technologies

- **Language:** Python
- **Data analysis:** pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine learning:** scikit-learn (Random Forest, RandomizedSearchCV, train/test split, cross-validation), imbalanced-learn (SMOTE)
- **Model persistence:** joblib
- **Dashboard:** Streamlit
- **Environment:** Jupyter Notebook (`main.ipynb`)

## Methods

1. **Data Cleaning** – Dropped PII/redundant columns, removed canceled orders, parsed order/shipping dates.
2. **Feature Engineering** – Derived `Order Processing Time`, `Delay` (actual − scheduled days), `Is_Delayed` flag, order month/day/hour, and a `Profitability Flag` (Profit / Loss / Break-Even) based on `Order Profit Per Order`.
3. **Exploratory Data Analysis**
   - Profitability distribution across orders.
   - Profit vs. delay-day relationship.
   - Bottleneck detection: % of late orders by region, customer segment, shipping mode, order status, type, and department.
   - Root cause analysis: top delay drivers per region.
   - Time-based trends: delay % by month, day of week, and hour of order.
4. **Modeling**
   - Features: `Type`, `Days for shipment (scheduled)`, `Category Name`, `Customer Segment`, `Department Name`, `Order Region`, `Shipping Mode`.
   - Categorical columns frequency-encoded.
   - Class imbalance handled with **SMOTE** on the training set.
   - Baseline **Random Forest Classifier**, then tuned with **RandomizedSearchCV** (5-fold CV, 20 iterations) over `n_estimators`, `max_depth`, `min_samples_split`, `min_samples_leaf`, `max_features`.
   - Evaluated with accuracy, precision, recall, classification report, confusion matrix, ROC curve/AUC, feature importance, and 5-fold cross-validation.
5. **Model Export** – Saved the trained model, frequency-encoding maps, and feature order as `.pkl` files with joblib for reuse in the Streamlit app.

## Key Insights

- **~54.7%** of all orders are delivered late; only **~45.3%** are on time.
- Late deliveries are associated with roughly **$2.1M** in reduced/lost profit against **$7.5M** total profit.
- **`Shipping Mode`** and **`Days for shipment (scheduled)`** are by far the strongest predictors of late delivery risk (feature importances of ~0.49 and ~0.47 respectively) — all other features (region, category, segment, department, type) contribute comparatively little.
- Delay rates and root causes vary meaningfully by region, shipping mode, and customer segment, pointing to specific operational bottlenecks rather than a single uniform cause.

## Dashboard/Model/Output

- **Model:** Tuned Random Forest Classifier — Accuracy **0.70**, Precision **0.88**, Recall **0.55** (5-fold CV mean accuracy ≈ **0.68**).
- **Outputs saved to `outputs/`:**
  - `models/best_model.pkl` – trained classifier
  - `models/frequency_maps.pkl` – frequency-encoding maps for categorical features
  - `models/feature_order.pkl` – expected feature column order
  - `figures/` – profitability distribution, confusion matrix, ROC curve, and other EDA charts
- **Dashboard (`app.py`):** A Streamlit app where a user selects order type, scheduled shipment days, category, customer segment, department, order region, and shipping mode, then gets a **Late Delivery / On-Time** prediction with a confidence score and an input summary table.

## How to Run this project?

1. **Clone/download the project** and ensure the following folder structure:
   ```
   project_root/
   ├── data/raw/DataCoSupplyChainDataset.csv
   ├── notebooks/main.ipynb
   ├── outputs/models/ (created by the notebook)
   ├── outputs/figures/ (created by the notebook)
   └── app.py
   ```
2. **Install dependencies:**
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn imbalanced-learn joblib streamlit
   ```
3. **Run the notebook** (`main.ipynb`) end-to-end to clean the data, run the EDA, train/tune the model, and generate the `outputs/models/*.pkl` files.
4. **Launch the dashboard:**
   ```bash
   streamlit run app.py
   ```
5. Open the local URL Streamlit provides, fill in the order details, and click **Predict** to see the late-delivery risk.

## Results & Conclusion

The tuned Random Forest model predicts late delivery risk with **70% accuracy** and **88% precision** on positive (late) predictions, making it reasonably reliable for flagging likely-late orders, though recall (55%) shows some late orders are still missed. The analysis confirms that **shipping mode and scheduled shipment duration** are the dominant drivers of delivery delays — far more influential than order region, product category, department, or customer segment. This suggests that operational improvements (e.g., shipping mode selection and realistic scheduling) offer the highest-leverage path to reducing late deliveries and their associated profit loss.
