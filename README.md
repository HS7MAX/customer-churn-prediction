# Customer Churn Prediction & Retention Analytics

An end-to-end machine learning project that analyzes banking customer data and predicts customer churn using Python and Scikit-learn.

## 📌 Project Overview

Customer churn is an important business problem where identifying customers who are likely to leave can help organizations understand customer behavior and plan retention strategies.

This project follows an end-to-end machine learning workflow:

**Data Loading → Data Inspection → Exploratory Data Analysis → Feature Engineering → Data Preprocessing → Model Training → Cross-Validation → Model Comparison → Model Selection → Evaluation → Feature Importance**

The project focuses on predicting whether a customer will churn based on demographic, financial, product-usage, and membership-related attributes.

---

## 🎯 Objective

The primary objective is to build and evaluate classification models that can predict customer churn.

The project also analyzes the dataset to identify patterns and features associated with customer churn.

---

## 📊 Dataset

The dataset contains **10,000 customer records and 12 columns**.

The target variable is `churn`:

* `0` → Customer retained
* `1` → Customer churned

### Target Distribution

* Retained customers: **7,963**
* Churned customers: **2,037**
* Churn rate: **20.37%**

### Features

| Feature            | Description                              |
| ------------------ | ---------------------------------------- |
| `customer_id`      | Unique customer identifier               |
| `credit_score`     | Customer credit score                    |
| `country`          | Customer country                         |
| `gender`           | Customer gender                          |
| `age`              | Customer age                             |
| `tenure`           | Number of years with the bank            |
| `balance`          | Customer account balance                 |
| `products_number`  | Number of products used by the customer  |
| `credit_card`      | Whether the customer has a credit card   |
| `active_member`    | Whether the customer is an active member |
| `estimated_salary` | Estimated customer salary                |
| `churn`            | Target variable                          |

---

## 🔎 Exploratory Data Analysis

The notebook performs exploratory analysis to understand the dataset and investigate relationships with churn.

The analysis includes:

* Dataset shape and structure
* Data types
* Descriptive statistics
* Missing-value checks
* Churn class distribution
* Numerical feature distributions
* Categorical feature analysis
* Feature relationships
* Correlation analysis

Visualizations are created using **Matplotlib** and **Seaborn**.

The target distribution shows moderate class imbalance, with **20.37% of customers classified as churned**.

---

## 🛠️ Feature Engineering

Additional features are created from the original customer attributes.

### Balance per Product

```python
balance_per_product = balance / products_number
```

This represents the customer's balance relative to the number of products used.

### Salary-Balance Ratio

```python
salary_balance_ratio = estimated_salary / balance
```

This represents the relationship between estimated salary and account balance.

### Age Group

Customers are grouped into:

* `<25`
* `25-34`
* `35-44`
* `45-54`
* `55-64`
* `65+`

### Tenure Bucket

Tenure is grouped into:

* `0`
* `1-2`
* `3-5`
* `6-10`
* `10+`

### High Balance

A binary feature is created to identify customers whose balance is above the calculated upper-quartile threshold.

---

## ⚙️ Data Preprocessing

The project uses Scikit-learn preprocessing components.

### Numerical Features

* Missing-value imputation using the median
* Standardization using `StandardScaler`

### Categorical Features

* Missing-value imputation using the most frequent value
* One-hot encoding using `OneHotEncoder`

A `ColumnTransformer` is used to apply appropriate transformations to numerical and categorical features.

The `customer_id` column is not used as a predictive feature.

---

## 🤖 Machine Learning Models

The project compares five classification algorithms:

1. **Logistic Regression**
2. **Random Forest**
3. **Gradient Boosting**
4. **AdaBoost**
5. **Support Vector Classifier (SVC)**

The models are evaluated using the same train/test setup and cross-validation approach.

---

## 🔬 Model Comparison

Models are compared using **Stratified 5-Fold Cross-Validation** with **ROC-AUC** as the primary comparison metric.

### Cross-Validation Results

| Model                 | Mean ROC-AUC | Standard Deviation |
| --------------------- | -----------: | -----------------: |
| Logistic Regression   |       0.7877 |             0.0244 |
| Random Forest         |       0.8486 |             0.0130 |
| **Gradient Boosting** |   **0.8628** |         **0.0097** |
| AdaBoost              |       0.8462 |             0.0133 |
| SVC                   |       0.8351 |             0.0104 |

### Selected Model

**Gradient Boosting Classifier**

Gradient Boosting achieved the highest mean cross-validated ROC-AUC among the evaluated models.

---

## 📈 Model Evaluation

The selected model is evaluated on a separate test set using:

* Accuracy
* Precision
* Recall
* F1-Score
* ROC-AUC
* Confusion Matrix

### Test Results

| Metric    |      Score |
| --------- | ---------: |
| Accuracy  | **86.80%** |
| Precision | **78.04%** |
| Recall    | **48.89%** |
| F1-Score  | **60.12%** |
| ROC-AUC   | **86.92%** |

These metrics provide different perspectives on the model's classification performance, particularly for the churn class.

---

## 🧩 Confusion Matrix

The test-set confusion matrix is:

|                      | Predicted: Retained | Predicted: Churn |
| -------------------- | ------------------: | ---------------: |
| **Actual: Retained** |                1537 |               56 |
| **Actual: Churn**    |                 208 |              199 |

The confusion matrix is used to examine correct predictions as well as false positives and false negatives.

---

## 🔍 Feature Importance

Feature importance is analyzed for the selected Gradient Boosting model.

This provides an indication of which transformed features contribute most to the model's predictions.

The notebook visualizes the most important features to make the model's results easier to interpret.

Feature importance represents predictive contribution and should not be interpreted as causal evidence.

---

## 💼 Business Perspective

The project connects customer churn prediction with a potential customer-retention use case.

A typical workflow can be represented as:

```text
Customer Data
      ↓
Machine Learning Model
      ↓
Churn Prediction
      ↓
Identify Higher-Risk Customers
      ↓
Retention Analysis
```

The model can therefore serve as a starting point for analyzing customer segments and developing data-driven retention strategies.

---

## 🧠 Key Takeaways

* The dataset contains **10,000 customer records** with a churn rate of **20.37%**.
* Exploratory analysis was performed to understand customer characteristics and churn patterns.
* Additional features were created from balance, salary, age, tenure, and product information.
* Five classification models were compared.
* Stratified 5-fold cross-validation was used for model comparison.
* Gradient Boosting achieved the highest mean ROC-AUC among the evaluated models.
* The final model achieved **86.92% ROC-AUC** on the test set.
* Multiple evaluation metrics were used instead of relying only on accuracy.
* Feature importance was analyzed to improve model interpretability.

---

## 🧰 Technologies Used

### Programming

* Python

### Data Analysis

* Pandas
* NumPy

### Data Visualization

* Matplotlib
* Seaborn

### Machine Learning

* Scikit-learn

---

## 🚀 How to Run

### 1. Clone the repository

```bash
git clone <your-repository-url>
cd customer-churn-prediction
```

### 2. Install the required libraries

```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
```

### 3. Start Jupyter Notebook

```bash
jupyter notebook
```

### 4. Open

```text
Analysis.ipynb
```

Make sure `customer_data.csv` is present in the same directory as the notebook.

---

## 🔮 Future Improvements

Possible extensions to the project include:

* Hyperparameter tuning
* Classification threshold optimization
* Precision-recall analysis
* Cost-sensitive churn prediction
* Customer risk segmentation
* Interactive visualization dashboard
* Model deployment
* Model monitoring

---

## ⚠️ Limitations

* The project uses a structured banking customer dataset rather than live production banking data.
* Model performance depends on the features and distribution present in the dataset.
* Feature importance indicates predictive contribution and does not establish causation.
* The current classification threshold has not been optimized for a specific business cost function.
* A production implementation would require additional validation, monitoring, privacy considerations, and business rules.

---

## 📌 Project Focus

**Machine Learning | Data Analytics | Business Analytics | Predictive Modeling | Customer Churn | Customer Retention | Python**
