# Yes Bank Stock Closing Price Prediction

A regression project that predicts the **monthly closing price** of Yes Bank stock from its monthly opening, highest and lowest prices, and studies how the stock's behaviour changed after the 2018 fraud case.

## Problem Statement
Yes Bank has been in the news since 2018 because of the fraud case involving its former founder, which had a major impact on its stock price. The goal is to predict the closing price of a month and to find which regression model does it most accurately.

## Dataset
- File: `data/data_YesBank_StockPrices.csv`
- 185 monthly records, July 2005 to November 2020
- Columns: `Date`, `Open`, `High`, `Low`, `Close` (prices in Rs)
- No duplicates and no missing values

## Approach
1. **Data understanding and wrangling**: converted `Date` to datetime, sorted by time, created helper features for analysis
2. **EDA**: 15 charts following the univariate, bivariate and multivariate approach
3. **Hypothesis testing**: t-test, Mann-Whitney U test and Pearson correlation test
4. **Pre-processing**: outliers kept (real market events), standard scaling inside a pipeline, chronological 80/20 split (148 months train, 37 months test)
5. **Modelling**: Linear Regression (with tuned Ridge), Random Forest and Gradient Boosting, tuned with time-series cross-validation
6. **Explainability**: model coefficients and permutation importance
7. **Deployment prep**: final model saved with `joblib` and reloaded for a sanity check

## Results (test set: Nov 2017 to Nov 2020)

| Model | MAE (Rs) | RMSE (Rs) | R2 | MAPE % |
|---|---|---|---|---|
| **Linear Regression (final)** | **9.78** | **15.82** | **0.985** | **11.9** |
| Ridge (tuned) | 9.79 | 15.82 | 0.985 | 11.9 |
| Gradient Boosting (tuned) | 13.00 | 21.30 | 0.972 | 15.1 |
| Random Forest (tuned) | 13.80 | 21.34 | 0.972 | 15.8 |
| Naive baseline (Close = Open) | 23.46 | 38.76 | 0.909 | - |

## Key Findings
- The price rose from about Rs 12 (2005) to a peak of Rs 367.90 (July 2018), then fell by more than 90% after the fraud case.
- Volatility roughly doubled after September 2018.
- Linear Regression beat the tree-based models because trees cannot predict outside the price range seen in training.
- High and Low are the most influential features (permutation importance).

## Limitations
The model estimates the closing price of the **same month** whose Open, High and Low are known. It is not a forecast of future months, and it makes larger errors in shock months such as October 2018 and March 2020.

## Project Structure
```
yesbank-stock-prediction/
├── data/        # dataset
├── notebooks/   # main notebook
├── models/      # saved model (joblib)
├── reports/     # exported reports
├── requirements.txt
└── README.md
```

## How to Run
```bash
git clone https://github.com/codeAbhi2/yesbank-stock-prediction.git
cd yesbank-stock-prediction
python -m venv venv
venv\Scripts\activate        # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/YesBank_Stock_Closing_Price_Prediction.ipynb
```

## Tech Stack
Python, Pandas, NumPy, Matplotlib, Seaborn, SciPy, Scikit-learn, Joblib