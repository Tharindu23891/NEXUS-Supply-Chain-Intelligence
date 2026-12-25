# NEXUS – Supply Chain Intelligence Platform

**Connecting data. Predicting risks. Enabling smarter decisions.**

NEXUS is an end-to-end supply chain intelligence project that combines data engineering, business intelligence, and machine learning to analyze supply chain operations and identify potential delivery risks.

The platform transforms raw supply chain data into structured datasets, analytical insights, interactive dashboards, and machine learning predictions.

## Project Objectives

The project focuses on addressing key supply chain challenges:

- Understanding late delivery patterns and shipping performance.
- Analyzing sales, revenue, and recorded profitability.
- Comparing performance across geographical markets and countries.
- Identifying factors associated with late deliveries.
- Supporting data-driven operational decisions.

## Technology Stack

| Area | Technologies |
|---|---|
| Programming | Python |
| Data Processing | Pandas, NumPy |
| Database | PostgreSQL |
| Data Analysis | SQL |
| Business Intelligence | Power BI |
| Machine Learning | Scikit-learn, XGBoost |
| Explainable AI | SHAP |
| Application Development | Streamlit |
| Development | Jupyter Notebook, VS Code |

## Project Architecture

```text
Raw Supply Chain Dataset
          |
          v
Python Data Cleaning
          |
          v
Data Validation
          |
          v
PostgreSQL Database
          |
          v
SQL Analytical Views
          |
          +--------------------+
          |                    |
          v                    v
    Power BI Dashboards   ML Pipeline
                               |
                               v
                        XGBoost Model
                               |
                               v
                         SHAP Analysis
                               |
                               v
                       Streamlit App
```

## Main Project Components

### 1. Data Engineering and Processing

- Processed the DataCo Smart Supply Chain dataset containing approximately 180,000 order-item records.
- Implemented data cleaning and preprocessing using Python.
- Performed data quality checks, including missing-value and duplicate validation.
- Loaded structured data into PostgreSQL.
- Developed reusable SQL analytical views for business reporting.

### 2. SQL Analytics and Database Management

Created analytical views to investigate:

- Delivery performance.
- Shipping method performance.
- Sales by product category.
- Category profitability.
- Market performance.
- Country performance.
- Monthly revenue trends.

### 3. Power BI – Supply Chain Intelligence Dashboard

Developed four interactive dashboard pages:

**Executive Overview**
- Overall business performance.
- Sales, revenue, and recorded profit.
- Key supply chain performance indicators.

**Delivery Intelligence**
- Delivery status distribution.
- Late delivery analysis.
- Shipping method comparisons.
- Regional delivery performance.

**Sales & Profitability**
- Revenue and recorded profit analysis.
- Product category performance.
- Discount analysis.
- Product profitability comparisons.

**Geographic & Market Intelligence**
- Market-level revenue analysis.
- Country-level business performance.
- Geographical comparisons.
- Regional delivery insights.


## 📊 Power BI Dashboard

The NEXUS Supply Chain Intelligence Platform includes four interactive Power BI dashboard pages designed to monitor supply chain performance and provide actionable business insights.

### 1. Executive Overview

![Executive Overview](assets/dashboard/executive_overview.png)

### 2. Delivery Intelligence

![Delivery Intelligence](assets/dashboard/delivery_intelligence.png)

### 3. Sales & Profitability

![Sales and Profitability](assets/dashboard/sales_profitability.png)

### 4. Geographic & Market Intelligence

![Geographic and Market Intelligence](assets/dashboard/geographic_market.png)





### 4. Machine Learning – Late Delivery Prediction

Developed an order-level binary classification model to identify orders associated with late delivery risk.

- Built an order-level dataset from the original order-item records.
- Implemented chronological training, validation, and testing.
- Evaluated Logistic Regression, Random Forest, and XGBoost models.
- Selected XGBoost for the final model.
- Applied threshold selection using validation data.
- Used SHAP to understand model feature contributions.

**Final model evaluation:**

| Metric | Result |
|---|---:|
| Accuracy | 60.13% |
| Late Delivery Precision | 59.08% |
| Late Delivery Recall | 99.53% |
| Late Delivery F1-score | 74.15% |
| ROC-AUC | 77.83% |

*Note: The selected classification threshold prioritizes identifying late orders, resulting in a high false-positive rate. The model is an experimental portfolio model and requires further evaluation before operational use.*

### 5. Streamlit Prediction Application

Developed an interactive web application with four main sections:

- **Overview:** Project introduction and key information.
- **Late Delivery Prediction:** Individual order prediction.
- **Batch Prediction:** Predictions for multiple orders using CSV uploads.
- **Model Insights:** Model evaluation metrics, confusion matrix, and SHAP feature importance.

## Project Structure

```text
NEXUS/
│
├── app/
│   └── streamlit_app.py
│
├── data/
│   ├── raw/
│   ├── processed/
│   └── external/
│
├── models/
│   └── nexus_late_delivery_model.joblib
│
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_cleaned_data_validation.ipynb
│   └── 03_late_delivery_prediction.ipynb
│
├── power bi/
│
├── reports/
│   ├── confusion_matrix.csv
│   ├── model_evaluation_metrics.csv
│   └── shap_feature_importance.csv
│
├── src/
│   ├── clean_data.py
│   ├── database.py
│   ├── load_data.py
│   └── predict.py
│
├── test_connection.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.12
- PostgreSQL
- Git
- Power BI Desktop (for dashboard exploration)

### 1. Clone the Repository

```bash
git clone https://github.com/Tharindu23891/NEXUS-Supply-Chain-Intelligence.git

cd NEXUS-Supply-Chain-Intelligence
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
```

Activate it on Windows:

```powershell
.\venv\Scripts\Activate.ps1
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Prepare the Dataset

Obtain the DataCo Smart Supply Chain dataset and place the original dataset in:

```text
data/raw/DataCoSupplyChainDataset.csv
```

The raw datasets are not included in this repository.

### 5. Configure PostgreSQL

Create a PostgreSQL database and configure the database connection settings required by the project.

Never commit database passwords or other credentials.

### 6. Run the Streamlit Application

```bash
streamlit run app/streamlit_app.py
```

## Future Improvements

- Integrate dbt for modular SQL transformations.
- Implement automated data quality testing.
- Introduce Apache Airflow for pipeline orchestration.
- Add pipeline monitoring and logging.
- Explore advanced AI-powered supply chain analytics.

## Author

**Tharindu Dissanaayaka**

BSc (Hons) in Information Technology – Data Science

GitHub: [Tharindu23891](https://github.com/Tharindu23891)

---


---
##  Streamlit Application

NEXUS includes an interactive Streamlit web application that allows users to explore supply chain insights and generate late delivery predictions using the trained XGBoost machine learning model.

### Application Features

- **Single Order Prediction:** Enter order details and predict the likelihood of late delivery.
- **Batch Prediction:** Upload a CSV file to generate predictions for multiple orders.
- **Model Performance:** Explore model evaluation metrics, including accuracy, precision, recall, F1-score and ROC-AUC.
- **Confusion Matrix:** Understand the model's classification performance.
- **Model Explainability:** Explore SHAP-based feature importance and understand the factors influencing late delivery predictions.

### Running the Application

Clone the repository and install the dependencies:

```bash
pip install -r requirements.txt
```

Configure your PostgreSQL credentials in the local `.env` file if you intend to use the database functionality.

Run the Streamlit application:

```bash
streamlit run app/streamlit_app.py
```

The application will open in your browser at the local Streamlit address.



---

## 🚀 Streamlit Application

The NEXUS platform includes an interactive Streamlit web application that enables users to generate late delivery predictions, perform batch predictions, and explore machine learning model insights.

### 1. Prediction Interface

![Prediction Interface](assets/streamlit/prediction_interface.png)

### 2. Batch Prediction

![Batch Prediction](assets/streamlit/batch_prediction.png)

### 3. Model Performance

![Model Performance](assets/streamlit/model_performance.png)

### 4. Model Explainability

![Model Explainability](assets/streamlit/model_explainability.png)
