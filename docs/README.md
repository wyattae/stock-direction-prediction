# Stock Market Direction Prediction Using Machine Learning

**An End-to-End Machine Learning Research Project**

**Author:** Wyatt Engel  
**Program:** Master of Science in Artificial Intelligence  
**Course:** COSC 635 — Capstone Project  
**Completed:** December 2026

[Full Academic Report](../notebooks/05_summary_report.ipynb) | [Repository Overview](../README.md) | [LinkedIn](https://www.linkedin.com/in/wyattaengel/)

---

## Project Overview

Can machine learning reliably predict whether a stock's closing price will increase on the following trading day?

This project investigates that question by developing and evaluating three machine learning models using historical Microsoft (MSFT) stock market data.

The project encompasses the complete machine learning development lifecycle, including exploratory data analysis, data preprocessing, feature engineering, model development, evaluation, and interpretation.

### Key Findings

- Logistic Regression achieved the highest testing accuracy of **49.40%**.
- None of the evaluated models meaningfully outperformed the majority-class baseline of **49.28%**.
- Increasing model complexity did not produce a clear predictive advantage.
- Rolling volatility was the highest-ranked feature in both traditional machine learning models.
- Classification metrics revealed a strong tendency to predict downward or unchanged price movements.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python 3.12 |
| Data Processing | pandas, NumPy |
| Machine Learning | scikit-learn |
| Deep Learning | TensorFlow, Keras |
| Data Visualization | Matplotlib |
| Development Environment | Visual Studio Code, Jupyter Notebook, Google Colab |
| Dependency Management | pip, Python virtual environments |
| Version Control | Git |

---

## Dataset and Exploratory Analysis

The project utilizes historical Microsoft stock data obtained from the [Huge Stock Market Dataset](https://www.kaggle.com/datasets/borismarjanovic/price-volume-data-for-all-us-stocks-etfs).

| Dataset Attribute | Value |
|---|---|
| Security | Microsoft (MSFT) |
| Raw Observations | 7,983 |
| Date Range | March 1986 – November 2017 |
| Model-Ready Observations | 7,963 |
| Training Observations | 6,369 |
| Testing Observations | 1,593 |
| Prediction Task | Binary Classification |

One boundary observation was excluded from training to prevent target overlap with the testing period.

### Historical Closing Prices

![Historical Closing Prices](figures/closing_price.png)

Microsoft's historical closing prices demonstrate substantial changes in price levels over time, motivating the use of relative rather than absolute price-derived features.

### Daily Return Distribution

![Daily Return Distribution](figures/daily_returns.png)

Daily returns are concentrated around zero but contain extreme positive and negative observations, illustrating the variability and uncertainty associated with financial time-series data.

### Target Class Distribution

![Target Class Distribution](figures/target_class_distribution.png)

The target class distribution changes between the training and testing periods. This provides important context for understanding the classification bias observed during model evaluation.

---

## Machine Learning Methodology

### Feature Engineering

Four predictive features were engineered from historical closing prices.

| Feature | Description |
|---|---|
| Daily_Return | Percentage change in daily closing price |
| MA_5 | Five-day moving average relative to the current closing price |
| MA_20 | Twenty-day moving average relative to the current closing price |
| Volatility_5 | Five-day rolling standard deviation of daily returns |

The prediction target was defined as:

- **Class 0:** The following trading day's closing price decreases or remains unchanged.
- **Class 1:** The following trading day's closing price increases.

### Implemented Models

| Model | Approach |
|---|---|
| Majority-Class Baseline | Establishes a reference performance benchmark using the training majority class |
| Logistic Regression | Linear classification using standardized input features |
| Random Forest | Ensemble learning using decision trees |
| LSTM | Recurrent neural network utilizing sequences of 20 trading days |

A chronological training and testing strategy was implemented to preserve temporal ordering and reduce the risk of data leakage.

---

## Experimental Results

### Model Accuracy

| Model | Testing Accuracy |
|---|---:|
| Majority-Class Baseline | 49.28% |
| Random Forest | 49.03% |
| **Logistic Regression** | **49.40%** |
| LSTM | 49.28% |

![Model Accuracy Comparison](figures/model_accuracy_comparison.png)

Although Logistic Regression achieved the highest testing accuracy, its improvement over the baseline represented only two additional correct predictions across 1,593 testing observations.

### Classification Performance

![Model Metrics Comparison](figures/model_metrics_comparison.png)

Additional classification metrics revealed important differences that were not apparent from accuracy alone.

Random Forest demonstrated stronger positive-class recall and F1 performance, while Logistic Regression achieved higher positive-class precision. However, balanced accuracy remained approximately 50% across the evaluated models.

### Confusion Matrix Analysis

![Model Confusion Matrices](figures/confusion_matrices.png)

All three machine learning models demonstrated a tendency to predict downward or unchanged stock price movements.

These results highlight the importance of evaluating classification behavior rather than relying exclusively on overall accuracy.

---

## Software Engineering and Reproducibility

The project was developed with an emphasis on modularity, maintainability, and reproducible experimentation.

Key engineering practices include:

- Reusable Python modules for preprocessing, feature engineering, and model evaluation.
- Standardized JSON result storage across model implementations.
- Chronological data partitioning and temporal leakage prevention.
- Consistent testing observations across all evaluated models.
- Documented dependencies and isolated Python environments.
- Version-controlled source code and experimental notebooks.

These practices provide a structured foundation for extending the project with additional datasets, features, and machine learning models.

---

## Limitations and Future Work

The experimental findings are limited to a single security, four engineered features, fixed model configurations, and one chronological testing period.

Future research opportunities include:

- Incorporating trading volume, additional technical indicators, and external economic data.
- Investigating financial news sentiment as a predictive feature.
- Exploring class weighting and classification threshold optimization.
- Implementing time-series cross-validation and systematic hyperparameter optimization.
- Expanding the dataset to include more recent observations and additional securities.
- Evaluating financial applicability through backtesting and transaction cost analysis.

---

## Conclusion

This project demonstrated that increasing machine learning model complexity does not necessarily improve predictive performance.

Although the evaluated models did not meaningfully outperform the majority-class baseline, the research successfully established an end-to-end machine learning workflow and identified important limitations associated with historical price-derived features.

The findings reinforce the importance of feature quality, rigorous evaluation, temporal integrity, and realistic expectations when applying machine learning to financial time-series data.

---

## Project Notebooks

| Notebook | Description |
|---|---|
| [00 — Exploratory Data Analysis](../notebooks/00_exploratory_analysis.ipynb) | Dataset exploration, descriptive statistics, and visualizations |
| [01 — Random Forest](../notebooks/01_random_forest.ipynb) | Ensemble model development and evaluation |
| [02 — Logistic Regression](../notebooks/02_logistic_regression.ipynb) | Linear classification and coefficient interpretation |
| [03 — LSTM](../notebooks/03_lstm.ipynb) | Sequential deep learning model development |
| [04 — Model Comparison](../notebooks/04_model_comparison.ipynb) | Comparative evaluation and experimental visualizations |
| [05 — Summary Report](../notebooks/05_summary_report.ipynb) | Complete academic research report |

For installation instructions and project execution, refer to the [root repository README](../README.md).

---

## About the Author

**Wyatt Engel**

Software Engineer | Graduate Student in Artificial Intelligence

Interested in software engineering, machine learning, artificial intelligence, and financial technology.

[Connect with me on LinkedIn](https://www.linkedin.com/in/wyattaengel/)

---

*This project was developed for educational and research purposes and is not intended to provide financial or investment advice.*