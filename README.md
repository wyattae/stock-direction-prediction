# Stock Market Direction Prediction Using Machine Learning

![Python](https://img.shields.io/badge/Python-3.12-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-Machine%20Learning-orange)
![TensorFlow](https://img.shields.io/badge/TensorFlow-Deep%20Learning-orange)
![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626)
![Status](https://img.shields.io/badge/Status-Research%20Complete-brightgreen)

An end-to-end machine learning research project investigating the effectiveness of traditional machine learning and deep learning techniques for predicting next-day stock market direction.

Developed as part of the Master of Science in Artificial Intelligence capstone project.

**Author:** Wyatt Engel  
**Course:** COSC 635 — Capstone Project  
**Date:** December 2026

---

## Project Documentation

| Resource | Description |
|---|---|
| [Academic Summary Report](notebooks/05_summary_report.ipynb) | Complete capstone research report, methodology, results, and conclusions |
| [Project Portfolio](docs/README.md) | Visual project overview, experimental findings, and technical accomplishments |
| [Model Comparison](notebooks/04_model_comparison.ipynb) | Detailed comparative evaluation of all implemented models |

---

## Project Overview

The primary objective of this project is to determine whether machine learning models can predict whether Microsoft's (MSFT) closing stock price will increase on the following trading day more effectively than a majority-class baseline.

The project implements three classification models:

- Random Forest
- Logistic Regression
- Long Short-Term Memory (LSTM)

Each model is evaluated using historical stock market data, consistent feature engineering, chronological data partitioning, and standardized classification metrics.

### Project Objectives

- Explore and preprocess historical financial time-series data.
- Engineer predictive features from historical stock prices.
- Develop traditional machine learning and deep learning models.
- Implement appropriate safeguards against temporal data leakage.
- Compare model performance against a majority-class baseline.
- Analyze model behavior, generalization, and predictive limitations.
- Establish a modular and reproducible machine learning workflow.

---

## Experimental Results

| Model | Testing Accuracy |
|---|---:|
| Majority-Class Baseline | 49.28% |
| Random Forest | 49.03% |
| **Logistic Regression** | **49.40%** |
| LSTM | 49.28% |

![Model Accuracy Comparison](docs/figures/model_accuracy_comparison.png)

Logistic Regression achieved the highest testing accuracy. However, none of the evaluated models demonstrated a meaningful predictive advantage over the majority-class baseline.

The findings highlight the importance of feature quality, appropriate evaluation methodology, and realistic expectations when applying machine learning to financial time-series data.

For additional visualizations and detailed findings, see the [Project Portfolio](docs/README.md).

---

## Dataset

**Source:** [Kaggle — Huge Stock Market Dataset](https://www.kaggle.com/datasets/borismarjanovic/price-volume-data-for-all-us-stocks-etfs)

The project utilizes historical Microsoft stock market data.

| Attribute | Value |
|---|---|
| Security | Microsoft (MSFT) |
| Raw Observations | 7,983 |
| Date Range | March 13, 1986 – November 10, 2017 |
| Model-Ready Observations | 7,963 |
| Training Observations | 6,369 |
| Testing Observations | 1,593 |
| Prediction Task | Binary Classification |

One boundary observation was excluded from training to prevent target overlap with the testing period.

### Engineered Features

| Feature | Description |
|---|---|
| Daily_Return | Percentage change in daily closing price |
| MA_5 | Five-day moving average relative to the current closing price |
| MA_20 | Twenty-day moving average relative to the current closing price |
| Volatility_5 | Five-day rolling standard deviation of daily returns |

### Prediction Target

- **Class 0:** The following trading day's closing price decreases or remains unchanged.
- **Class 1:** The following trading day's closing price increases.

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

## Project Structure

```text
stock-direction-prediction/
├── data/
│   └── raw/
│       └── msft.us.txt
├── docs/
│   ├── figures/
│   │   ├── closing_price.png
│   │   ├── confusion_matrices.png
│   │   ├── daily_returns.png
│   │   ├── model_accuracy_comparison.png
│   │   ├── model_metrics_comparison.png
│   │   └── target_class_distribution.png
│   └── README.md
├── notebooks/
│   ├── 00_exploratory_analysis.ipynb
│   ├── 01_random_forest.ipynb
│   ├── 02_logistic_regression.ipynb
│   ├── 03_lstm.ipynb
│   ├── 04_model_comparison.ipynb
│   └── 05_summary_report.ipynb
├── results/
│   └── ... (model evaluation JSON files)
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── features.py
│   └── evaluation.py
├── .gitignore
├── requirements.txt
└── README.md
```

The raw dataset must be downloaded separately. Model evaluation files and visualizations can be regenerated by executing the corresponding notebooks.

### Shared Python Modules

| Module | Responsibility |
|---|---|
| [preprocessing.py](src/preprocessing.py) | Dataset loading, cleaning, and chronological data partitioning |
| [features.py](src/features.py) | Feature engineering, target creation, and model data preparation |
| [evaluation.py](src/evaluation.py) | Standardized classification metrics, baseline evaluation, and JSON result storage |

Shared modules reduce duplicated code and promote consistent experimental methodology across model implementations.

---

## Getting Started

### 1. Prerequisites

- Python 3.12
- Git
- Visual Studio Code with the Python and Jupyter extensions, or Jupyter Notebook
- Kaggle dataset access

### 2. Clone the Repository

```bash
git clone https://github.com/wyattae/stock-direction-prediction.git
cd stock-direction-prediction
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the virtual environment using the appropriate command for your operating system and terminal.

**Windows — Git Bash**

```bash
source .venv/Scripts/activate
```

**Windows — PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS**

```bash
source .venv/bin/activate
```

### 4. Install Dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 5. Download the Dataset

Download the [Huge Stock Market Dataset](https://www.kaggle.com/datasets/borismarjanovic/price-volume-data-for-all-us-stocks-etfs) from Kaggle.

Extract the Microsoft stock data file and place it in the following directory:

```text
data/raw/msft.us.txt
```

Create the directory if it does not already exist.

### 6. Configure the Development Environment

Open the repository in Visual Studio Code and select the `.venv` Python interpreter as the Jupyter notebook kernel.

Alternatively, launch Jupyter Notebook from the activated virtual environment if Jupyter Notebook is installed.

```bash
jupyter notebook
```

---

## Running the Project

The recommended notebook execution order is:

| Order | Notebook | Purpose |
|---:|---|---|
| 1 | [00 — Exploratory Data Analysis](notebooks/00_exploratory_analysis.ipynb) | Explore the dataset and generate descriptive visualizations |
| 2 | [01 — Random Forest](notebooks/01_random_forest.ipynb) | Train and evaluate the Random Forest classifier |
| 3 | [02 — Logistic Regression](notebooks/02_logistic_regression.ipynb) | Train and evaluate the Logistic Regression classifier |
| 4 | [03 — LSTM](notebooks/03_lstm.ipynb) | Train and evaluate the LSTM neural network |
| 5 | [04 — Model Comparison](notebooks/04_model_comparison.ipynb) | Aggregate evaluation results and generate comparison visualizations |
| 6 | [05 — Summary Report](notebooks/05_summary_report.ipynb) | Review the complete academic research report |

The individual model notebooks utilize shared preprocessing, feature engineering, and evaluation modules.

The model comparison notebook requires the JSON evaluation results generated by the model notebooks.

The summary report utilizes the generated evaluation results and exported visualizations.

### Reproducibility

Random seeds are configured where applicable to improve experimental reproducibility.

However, minor differences in results may occur across operating systems, hardware configurations, library versions, and deep learning execution environments.

---

## Evaluation Methodology

All models are evaluated using a common chronological testing period.

Evaluation metrics include:

- Accuracy
- Precision
- Recall
- F1 score
- Balanced accuracy
- Macro F1 score
- Confusion matrices
- Majority-class baseline comparison

Chronological data partitioning, appropriate feature scaling, boundary observation exclusion, and LSTM sequence alignment are used to reduce the risk of temporal data leakage.

---

## Future Work

Potential opportunities for further research include:

- Additional technical indicators and predictive features.
- Financial news sentiment and macroeconomic data.
- Class weighting and classification threshold optimization.
- Time-series cross-validation and walk-forward validation.
- Systematic hyperparameter optimization.
- Expanded historical datasets and additional securities.
- Financial backtesting and transaction cost analysis.

---

## Author

**Wyatt Engel**

Software Engineer | Master of Science in Artificial Intelligence

Interests include software engineering, artificial intelligence, machine learning, and financial technology.

[Connect with me on LinkedIn](https://www.linkedin.com/in/wyattaengel/)

---

## Acknowledgments

- Kaggle and the contributors to the Huge Stock Market Dataset.
- The open-source communities supporting Python, scikit-learn, TensorFlow, pandas, NumPy, and Jupyter.
- Faculty and classmates who provided guidance and feedback throughout the capstone project.

---

## Disclaimer

This project was developed for educational and research purposes only. The experimental results do not establish profitable trading performance and should not be interpreted as financial or investment advice.