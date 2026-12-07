# Stock Market Direction Prediction Using Machine Learning

## Project Overview

This project explores the use of machine learning algorithms to predict short-term stock market price movements using historical financial data.

The primary objective is to predict whether Microsoft's (MSFT) closing stock price will increase on the following trading day.

This project is being developed as part of a graduate-level machine learning capstone.

## Project Objectives

- Explore and preprocess historical stock market data.
- Engineer predictive features using historical prices and technical indicators.
- Develop and evaluate supervised machine learning classification models.
- Compare model performance against simple baseline strategies.
- Investigate the effectiveness of traditional machine learning and deep learning approaches for financial time-series prediction.

## Dataset

**Source:** [Kaggle — Huge Stock Market Dataset](https://www.kaggle.com/datasets/borismarjanovic/price-volume-data-for-all-us-stocks-etfs)

The project uses historical Microsoft (MSFT) stock data.

**Dataset characteristics:**

- 7,983 trading observations
- Date range: March 13, 1986 – November 10, 2017
- Daily opening, high, low, and closing prices
- Trading volume

The dataset is used for educational and research purposes.

## Technologies

- Python 3.12
- Pandas and NumPy
- Scikit-learn
- TensorFlow and Keras
- Matplotlib
- Seaborn
- Jupyter Notebook
- Visual Studio Code
- Git and GitHub

## Project Structure

```text
stock-direction-prediction/
├── data/
│   └── raw/
│       └── msft.us.txt
├── notebooks/
│   ├── 00_exploratory_analysis.ipynb
│   ├── 01_random_forest.ipynb
│   ├── 02_logistic_regression.ipynb
│   ├── 03_lstm.ipynb
│   └── 04_model_comparison.ipynb
├── results/
│   ├── random_forest.json
│   ├── logistic_regression.json
│   ├── lstm.json
│   └── majority_class_baseline.json
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── features.py
│   └── evaluation.py
├── .gitignore
├── requirements.txt
└── README.md
```

### Shared Python Modules

- `preprocessing.py`: Dataset loading, data cleaning, and chronological train/test splitting.
- `features.py`: Feature engineering, target variable creation, and model data preparation.
- `evaluation.py`: Standardized model evaluation metrics, majority-class baseline comparisons, and automated export of evaluation results to JSON files.

The shared modules ensure consistent data preparation and evaluation across all three machine learning models while reducing duplicated code.

## Methodology

### 1. Exploratory Data Analysis

Initial analysis includes:

- Inspecting dataset structure and data types.
- Identifying missing values and anomalous observations.
- Analyzing historical closing prices.
- Calculating and visualizing daily returns.
- Investigating extreme price movements.

### 2. Feature Engineering

All three machine learning models utilize the same four engineered features to ensure consistency when comparing model performance.

| Feature | Description |
|---|---|
| Daily Return | Percentage change in closing price |
| MA_5 | Five-day moving average relative to current closing price |
| MA_20 | Twenty-day moving average relative to current closing price |
| Volatility_5 | Five-day rolling standard deviation of daily returns |

### 3. Target Variable

The prediction target is a binary classification variable:

- **1:** The following trading day's closing price increases.
- **0:** The following trading day's closing price decreases or remains unchanged.

### 4. Model Training

The dataset is divided chronologically into:

- **80% training data**
- **20% testing data**

A chronological split is used instead of random sampling to preserve the temporal ordering of financial observations and reduce the risk of look-ahead bias.

### Implemented Models

Three machine learning models have been implemented:

- **Random Forest:** A tree-based ensemble classification model.
- **Logistic Regression:** A traditional classification model utilizing standardized input features.
- **Long Short-Term Memory (LSTM):** A recurrent neural network utilizing sequences of 20 trading days to capture temporal relationships.

Each model is implemented in a dedicated Jupyter Notebook and utilizes shared Python modules for data preprocessing, feature engineering, and evaluation.

### 5. Model Evaluation

Models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Confusion matrix
- Majority-class baseline comparison

## Initial Results — Random Forest

The initial Random Forest classifier was trained using 100 decision trees with a maximum depth of 5.

| Metric | Result |
|---|---|
| Random Forest Accuracy | 49.22% |
| Majority-Class Baseline Accuracy | 49.28% |
| Class 0 Recall | 90% |
| Class 1 Recall | 10% |
| Test Observations | 1,593 |

The initial model did not outperform the majority-class baseline.

The model demonstrated a strong tendency to predict downward or unchanged price movements, resulting in low recall for upward price movements.

These results establish a benchmark for future model development.

## Planned Development

- [x] Establish project environment and repository
- [x] Perform exploratory data analysis
- [x] Clean and preprocess historical stock data
- [x] Engineer initial technical indicators
- [x] Train and evaluate Random Forest
- [x] Train and evaluate Logistic Regression
- [x] Develop and evaluate an LSTM neural network
- [x] Implement reusable data preprocessing module
- [x] Implement reusable feature engineering module
- [x] Implement standardized model evaluation module
- [x] Refactor notebooks to reduce duplicated code
- [x] Verify local notebook execution
- [x] Compare model performance
- [ ] Investigate additional predictive features
- [ ] Investigate hyperparameter tuning and time-series cross-validation
- [ ] Document final findings and limitations

## Getting Started

### 1. Prerequisites

- Python 3.12
- Git
- Visual Studio Code with the Python and Jupyter extensions, or Jupyter Notebook

### 2. Clone the repository

```bash
git clone https://github.com/wyattae/stock-direction-prediction.git
cd stock-direction-prediction
```

### 3. Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment on Windows using Git Bash:

```bash
source .venv/Scripts/activate
```

### 4. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 5. Download the dataset

Download the [Huge Stock Market Dataset](https://www.kaggle.com/datasets/borismarjanovic/price-volume-data-for-all-us-stocks-etfs) from Kaggle.

Create the `data/raw/` directory and place the Microsoft stock file at:

```text
data/raw/msft.us.txt
```

### 6. Run the notebooks

Open the repository in Visual Studio Code and select the `.venv` Python environment as the Jupyter kernel.

The recommended notebook execution order is:

1. `00_exploratory_analysis.ipynb`
2. `01_random_forest.ipynb`
3. `02_logistic_regression.ipynb`
4. `03_lstm.ipynb`

Each model notebook can be executed independently and imports reusable Python functions from the `src/` directory.

The exploratory analysis notebook is recommended for understanding the dataset but is not required before executing the model notebooks.

## Limitations

Financial market movements are influenced by numerous factors that may not be captured by historical price and volume data alone.

The initial model uses a limited set of technical indicators and a single chronological train/test split. Its results should not be interpreted as evidence of profitable trading performance.

Additional evaluation will be necessary to determine whether more complex models provide meaningful predictive improvements.

## Disclaimer

This project is intended for educational and research purposes only. It does not provide financial or investment advice.