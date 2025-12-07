# 🏦 Customer Churn Prediction Project (End-to-End ML)

This project presents an end-to-end Machine Learning solution designed to predict customer attrition (Churn) for a bank, allowing for timely intervention and customer retention strategies.

This comprehensive project was developed in a single day, successfully tackling common real-world challenges like class imbalance.

---

## 🎯 Project Goal & Key Performance

The primary business goal was to build a model with high **Recall** for the Churn class (1), ensuring that high-risk customers are identified and saved before they leave.

| Metric                     | Target            | Result (Optimized XGBoost) | Interpretation                                                                  |
| :------------------------- | :---------------- | :------------------------- | :------------------------------------------------------------------------------ |
| **ROC AUC Score**          | > 0.80 (Good)     | **0.8803**                 | Excellent overall classification performance.                                   |
| **Recall (Churn/Class 1)** | > 0.70 (Critical) | **0.79**                   | The model successfully identifies **79%** of customers who will actually leave. |

---

## 🛠️ Project Stack & Technologies

| Category                 | Tools / Libraries         | Purpose                                                 |
| :----------------------- | :------------------------ | :------------------------------------------------------ |
| **Programming Language** | Python (3.x)              | Core development language.                              |
| **Data Handling**        | Pandas, NumPy             | Data manipulation and numerical operations.             |
| **Machine Learning**     | **XGBoost**, Scikit-learn | Advanced classification and modeling.                   |
| **Deployment Sim.**      | **Streamlit**             | Creating an interactive web application for prediction. |
| **Version Control**      | Git, GitHub               | Project tracking and sharing.                           |

---

## ⚙️ Methodology & ML Strategy

The project followed a standard Data Science lifecycle, with special emphasis on handling **Class Imbalance**.

### 1. Data Preparation & Feature Engineering

- **Initial Findings:** The dataset exhibited severe **Class Imbalance** (approx. 80% Non-Churn vs. 20% Churn).
- **Preprocessing:** Categorical variables (`Gender`, `Geography`) were encoded, and numerical features were standardized using **StandardScaler**.

### 2. Modeling & Optimization

- **Baseline Model:** Logistic Regression yielded a poor Recall of **0.20**.
- **Advanced Model:** **XGBoost** was selected for its high performance.
- **Imbalance Handling:** The critical **`scale_pos_weight`** parameter ($\approx 3.9$) was used during training to force the model to prioritize the minority (Churn) class, immediately boosting Recall.
- **Hyperparameter Tuning:** **RandomizedSearchCV** was applied to find the optimal parameters, pushing the final performance to **0.79 Recall** and **0.88 ROC AUC**.

### 3. Interactive Deployment (Inference)

The final optimized model and scaler were serialized (`.pkl` files) and integrated into a **Streamlit** web application (`app.py`), allowing any user to input customer features and instantly receive a Churn risk assessment.

---

## 🚀 How to Run the Project Locally

To run this project, follow these steps:

### 1. Clone the Repository

```bash
git clone [YOUR-GITHUB-REPO-LINK]
cd Churn_Prediction_Project
```

### 2.Setup Virtual Environment

```bash
# Assuming you have Python installed
python -m venv venv
source venv/bin/activate

### 3. Install Dependencies
Install all required libraries listed in the requirements.txt file:

Bash

pip install -r requirements.txt


### 4. Run the Streamlit Application
Execute the prediction app. This will open the interactive web application in your browser (http://localhost:8501).

Bash

streamlit run app.py
5. Re-Train the Model (Optional)
If you wish to inspect or re-train the model, run the Jupyter Notebooks in sequential order (1_EDA.ipynb -> 4_inference.ipynb).


🤝 Contribution
[If you have any collaborators, list them here. Otherwise, you can leave this section out or mention your name.]
```
