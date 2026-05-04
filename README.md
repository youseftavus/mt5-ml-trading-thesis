mt5-ml-trading-thesis
Improving a rule based trading strategy with a machine learning filter in MetaTrader 5

Rule Based Trading with a Machine Learning Filter
This repository contains the implementation and experimental results for a bachelor's thesis on improving a rule based trading strategy with a supervised machine learning filter. The study compares a baseline MetaTrader 5 strategy with an ML enhanced version that uses the same trading logic but applies a logistic regression filter before trade execution.

Research Question
To what extent can a rule based trading strategy based on technical indicators be improved by using a supervised machine learning model as a trade filter, under strict risk management constraints and a time ordered evaluation procedure?

Implementation Overview
Platform: MetaTrader 5
Languages: MQL5 and Python
Instrument: NAS100
Timeframe: M15
Baseline logic: SMA trend filter, Bollinger Band entry logic, ATR based stop loss
ML model: Logistic regression
Features: RSI, ATR, dist_ma, dist_bb, hour, rsi_dist
Final risk/reward ratio: 1:2
Final ML threshold: 0.50
Evaluation: Historical backtesting and short live forward testing on a demo account

Repository Structure
nas100_m15_trading_ea.mq5: Final Expert Advisor used for both baseline and ML enhanced execution
train_ml_filter.py: Python script for dataset construction, logistic regression training, threshold analysis, and MQL5 ready output
BASELINE.html: MetaTrader 5 Strategy Tester report for the final baseline backtest
ML ENCHANCED BASELINE.html: MetaTrader 5 Strategy Tester report for the final ML enhanced backtest

Experimental Workflow
Run the EA in MT5 with InpUseMLFilter = false
Export the generated CSV trade log
Build the trade level dataset in Python
Split the dataset in time order into training and hold out subsets
Train the logistic regression model
Evaluate threshold values on the hold out subset
Copy the learned coefficients into the EA
Run the EA again with InpUseMLFilter = true and InpMLThreshold = 0.50
Compare baseline and ML enhanced results

Main Results
Historical Backtest
Baseline: 2399 trades, net profit -7006.68, profit factor 0.89
ML Enhanced: 1093 trades, net profit 1300.17, profit factor 1.05

Forward Test
The short live forward test produced a more mixed outcome, where the baseline strategy outperformed the ML enhanced version during the observed week, while the ML enhanced strategy executed substantially fewer trades.

Python Dependencies
pandas
numpy
scikit-learn