# UPI Fraud Detection — Machine Learning Project

An end-to-end machine learning project focused on identifying fraudulent UPI transactions using data preprocessing, exploratory data analysis, feature engineering, imbalanced-data handling, and multiple classification algorithms.

## Why This Project?

Unified Payments Interface (UPI) has become one of India's most widely used digital payment systems. As digital transactions grow, detecting fraudulent activities becomes an important challenge for banks and financial technology companies.

This project explores how machine learning can help identify suspicious transactions by analysing transaction behaviour and patterns.

The objective is to build and evaluate fraud detection models that can distinguish between legitimate and fraudulent transactions.

## Dataset

The project uses a synthetic UPI transaction dataset containing:

- 20,000 transactions
- 2,000 users
- 400 merchants
- 30 transaction-level columns
- 12 months of transaction data (January–December 2024)

### Transaction Distribution

| Transaction Category | Count | Percentage |
|---|---:|---:|
| Legitimate | 19,237 | 96.19% |
| Fraudulent | 763 | 3.82% |
| Total | 20,000 | 100% |

The dataset contains an imbalanced target variable, making fraud detection more challenging.

## Tech Stack

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- XGBoost
- LightGBM
- TensorFlow / Keras
- Joblib
- Google Colab
- GitHub

## Project Structure

```text
UPI-Fraud-Detection/
│
├── UPI_Fraud_Detection.ipynb
│
├── models/
│   └── UPI_Fraud_Detection_Model.pkl
│
├── images/
│   ├── fraud_distribution.png
│   ├── confusion_matrix.png
│   └── model_comparison.png
│
├── README.md
├── requirements.txt
└── .gitignore
```

## Project Workflow

1. Import Dependencies
2. Load Dataset
3. Dataset Understanding
4. Data Preprocessing
5. Exploratory Data Analysis (EDA)
6. Feature Engineering
7. Chronological Train-Test Split
8. Handle Imbalanced Data
9. Data Standardization
10. Model Training
11. Model Evaluation
12. Model Comparison
13. Test New Transactions
14. Save the Best Model

## Machine Learning Models

The project explores multiple classification algorithms:

- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
- LightGBM
- Long Short-Term Memory (LSTM)
- Gated Recurrent Unit (GRU)

## Model Evaluation

Because fraudulent transactions represent only approximately 3.82% of the dataset, accuracy alone is not sufficient to evaluate model performance.

The project focuses on:

- Accuracy
- Precision
- Recall
- F1-score
- Precision-Recall AUC (PR-AUC)

### Final Model Comparison

| Evaluation Metric | Logistic Regression | LightGBM |
|---|---:|---:|
| Accuracy | 69.60% | 90.78% |
| Precision | 7.83% | 11.48% |
| Recall | 60.87% | 19.25% |
| F1-score | 13.88% | 14.39% |
| PR-AUC | 10.00% | 7.44% |

### Model Selection

Logistic Regression achieved higher recall and PR-AUC, while LightGBM achieved higher accuracy, precision, and F1-score.

Logistic Regression was provisionally selected because identifying a greater proportion of fraudulent transactions is an important objective in fraud detection.

However, both models have limitations, particularly in precision. Further threshold tuning and model optimisation are needed to improve performance and reduce false alarms.

## Fraud Detection Demonstration

The project includes a demonstration using a sample transaction.

Example:

```text
========================================
       UPI FRAUD DETECTION SYSTEM
========================================

Transaction Amount: ₹15,000

Prediction: Potential Fraud

Fraud Probability: 97.07%

========================================
```

This is a demonstration prediction and should not be interpreted as a guarantee of real-world fraud detection.

## Visualizations

The project includes visual analysis to understand:

- Legitimate vs fraudulent transaction distribution
- Confusion matrix
- Machine learning model comparison

Visualizations are available in the `images/` directory.

## Saved Model

The selected Logistic Regression model is saved using Joblib.

```python
import joblib

joblib.dump(
    logistic_model,
    "UPI_Fraud_Detection_Model.pkl"
)
```

## Future Improvements

- Improve fraud detection precision.
- Perform hyperparameter tuning.
- Experiment with classification thresholds.
- Explore advanced ensemble techniques.
- Improve detection of fraudulent transaction patterns.
- Develop a real-time fraud detection application.

## Important Note

This project uses synthetic transaction data for educational and portfolio purposes. It is not connected to actual UPI payment systems and should not be used to make real financial decisions.

## Author

**Raam Kumar**

MBA — AI & Data Science

GitHub: [@Databyrk](https://github.com/Databyrk)

**Areas of Interest:** Data Science | Machine Learning | Data Analytics | Business Intelligence
