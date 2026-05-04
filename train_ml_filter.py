import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from pathlib import Path

# Train logistic regression filter for the MT5 trade dataset.
# Input: CSV exported by the baseline MT5 EA
# Output: threshold analysis, trade dataset, test predictions, and MQL5-ready coefficients

# Update CSV_FILE to the exported MT5 log file before running.
CSV_FILE = "nas100_trade_features_NEW_BASELINE_ML.csv"
OUTPUT_DIR = "ml_output_rr2"
TRAIN_RATIO = 0.70
THRESHOLDS = [0.38, 0.39, 0.40, 0.42, 0.45, 0.48, 0.50]

FEATURE_COLS = ["rsi", "atr", "dist_ma", "dist_bb", "hour", "rsi_dist"]


def load_mt5_csv(csv_file: str) -> pd.DataFrame:
    df = pd.read_csv(csv_file, sep=";")
    df.columns = [c.strip() for c in df.columns]

    if "time" in df.columns:
        df["time"] = pd.to_datetime(
            df["time"],
            format="%Y.%m.%d %H:%M",
            errors="coerce"
        )

    numeric_cols = [
        "accepted", "deal_ticket", "position_id", "volume", "price",
        "sl", "tp", "rr", "ma", "rsi", "atr", "bb_upper", "bb_lower",
        "dist_ma", "dist_bb", "ml_prob", "profit",
    ]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def build_trade_dataset(df: pd.DataFrame) -> pd.DataFrame:
    entries = df[
        (df["event"] == "ENTRY") &
        (df["position_id"] > 0) &
        (df["accepted"] == 1)
    ].copy()

    if "reason" in entries.columns:
        entries = entries[entries["reason"].isin(["BASELINE", "ML_FILTERED"])].copy()

    exits = df[
        (df["event"] == "EXIT") &
        (df["position_id"] > 0)
    ].copy()

    exit_profit = exits.groupby("position_id", as_index=False)["profit"].sum()
    exit_profit.rename(columns={"profit": "total_exit_profit"}, inplace=True)

    trades = entries.merge(exit_profit, on="position_id", how="inner")
    trades["label"] = (trades["total_exit_profit"] > 0).astype(int)

    # Extended features — must match EA logic exactly
    trades["hour"]     = trades["time"].dt.hour
    trades["rsi_dist"] = (trades["rsi"] - 50).abs()

    keep_cols = [
        "time", "position_id", "direction", "rr",
        "rsi", "atr", "dist_ma", "dist_bb",
        "hour", "rsi_dist",
        "total_exit_profit", "label",
    ]

    trades = trades[keep_cols].copy()
    trades = trades.dropna().sort_values("time").reset_index(drop=True)
    return trades


def time_ordered_split(df: pd.DataFrame, train_ratio: float = 0.70):
    split_idx = int(len(df) * train_ratio)
    return df.iloc[:split_idx].copy(), df.iloc[split_idx:].copy()


def standardize(train_df, test_df, feature_cols):
    means = train_df[feature_cols].mean()
    stds  = train_df[feature_cols].std(ddof=0).replace(0, 1.0)
    X_train = (train_df[feature_cols] - means) / stds
    X_test  = (test_df[feature_cols]  - means) / stds
    return X_train, X_test, means, stds


def compute_trade_metrics(df: pd.DataFrame, selected_mask: pd.Series):
    chosen = df[selected_mask].copy()
    if len(chosen) == 0:
        return {"trades": 0, "win_rate": np.nan, "avg_profit": np.nan,
                "avg_loss": np.nan, "profit_factor": np.nan, "expectancy": np.nan}

    profits = chosen["total_exit_profit"]
    wins    = profits[profits > 0]
    losses  = profits[profits <= 0]

    gross_profit  = wins.sum()    if len(wins)   > 0 else 0.0
    gross_loss    = -losses.sum() if len(losses) > 0 else 0.0
    profit_factor = gross_profit / gross_loss if gross_loss > 0 else np.nan

    return {
        "trades":        int(len(chosen)),
        "win_rate":      float((profits > 0).mean()),
        "avg_profit":    float(wins.mean())   if len(wins)   > 0 else 0.0,
        "avg_loss":      float(losses.mean()) if len(losses) > 0 else 0.0,
        "profit_factor": float(profit_factor) if not np.isnan(profit_factor) else np.nan,
        "expectancy":    float(profits.mean()),
    }


def main():
    output_path = Path(OUTPUT_DIR)
    output_path.mkdir(parents=True, exist_ok=True)

    print(f"Reading CSV: {CSV_FILE}")
    raw_df = load_mt5_csv(CSV_FILE)

    print("Building trade-level dataset from ENTRY/EXIT rows...")
    trades = build_trade_dataset(raw_df)

    if len(trades) < 30:
        print("Too few trades after processing. Check CSV structure.")
        return

    print(f"\nUsable trades: {len(trades)}")

    print("\n=== LABEL DISTRIBUTION ===")
    dist = trades["label"].value_counts(normalize=True)
    print(f"  Win  (1): {dist.get(1, 0):.2%}")
    print(f"  Loss (0): {dist.get(0, 0):.2%}")

    print("\n=== WIN RATE PER HOUR (all trades) ===")
    hourly = trades.groupby("hour")["label"].agg(["mean", "count"])
    hourly.columns = ["win_rate", "trades"]
    print(hourly.to_string())

    trades.to_csv(output_path / "trade_dataset.csv", index=False)

    train_df, test_df = time_ordered_split(trades, TRAIN_RATIO)
    print(f"\nTrain trades: {len(train_df)}")
    print(f"Test trades : {len(test_df)}")

    X_train, X_test, means, stds = standardize(train_df, test_df, FEATURE_COLS)
    y_train = train_df["label"].astype(int)
    y_test  = test_df["label"].astype(int)

    model = LogisticRegression(max_iter=1000, class_weight="balanced")
    model.fit(X_train, y_train)

    test_df = test_df.copy()
    test_df["prob_profit"] = model.predict_proba(X_test)[:, 1]

    print("\n=== PROBABILITY SUMMARY (TEST SET) ===")
    print(test_df["prob_profit"].describe())

    print("\n=== PROBABILITY QUANTILES ===")
    print(test_df["prob_profit"].quantile([0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]))

    print("\n=== TOP 20 HIGHEST PROBABILITIES ===")
    print(test_df["prob_profit"].sort_values(ascending=False).head(20).to_string(index=False))

    test_df["pred_label_050"] = (test_df["prob_profit"] >= 0.50).astype(int)
    test_df.to_csv(output_path / "test_predictions.csv", index=False)

    print("\n=== MODEL SUMMARY ===")
    print(f"Intercept: {model.intercept_[0]:.10f}")
    for name, coef in zip(FEATURE_COLS, model.coef_[0]):
        print(f"  {name}: {coef:.10f}")

    print("\n=== TRAIN STANDARDIZATION VALUES ===")
    for col in FEATURE_COLS:
        print(f"  {col}: mean={means[col]:.10f}, std={stds[col]:.10f}")

    print("\n=== CLASSIFICATION REPORT (threshold=0.50) ===")
    print(classification_report(y_test, test_df["pred_label_050"], target_names=["Loss", "Win"]))

    results = []
    print("\n=== THRESHOLD RESULTS (TEST SET ONLY) ===")
    for thr in THRESHOLDS:
        mask    = test_df["prob_profit"] >= thr
        metrics = compute_trade_metrics(test_df, mask)
        metrics["threshold"] = thr
        results.append(metrics)
        pf_str = f"{metrics['profit_factor']:.4f}" if not np.isnan(metrics['profit_factor']) else "N/A"
        print(
            f"  Threshold {thr:.2f} | "
            f"Trades={metrics['trades']:>4} | "
            f"WinRate={metrics['win_rate']:.4f} | "
            f"ProfitFactor={pf_str} | "
            f"Expectancy={metrics['expectancy']:.4f}"
        )

    results_df = pd.DataFrame(results)
    results_df.to_csv(output_path / "threshold_results.csv", index=False)

    print("\n=== THRESHOLD SWEEP ===")
    for thr in [0.37, 0.38, 0.39, 0.40, 0.41, 0.45, 0.50]:
        count = (test_df["prob_profit"] >= thr).sum()
        print(f"  Threshold {thr:.2f}: {count} trades")

    baseline_metrics = compute_trade_metrics(
        test_df, pd.Series([True] * len(test_df), index=test_df.index)
    )
    print("\n=== BASELINE METRICS (TEST SET, ALL TRADES) ===")
    pf_str = f"{baseline_metrics['profit_factor']:.4f}" if not np.isnan(baseline_metrics['profit_factor']) else "N/A"
    print(
        f"  Trades={baseline_metrics['trades']} | "
        f"WinRate={baseline_metrics['win_rate']:.4f} | "
        f"ProfitFactor={pf_str} | "
        f"Expectancy={baseline_metrics['expectancy']:.4f}"
    )

    # --- MQL5-ready output — alla 6 features ---
    feat_idx = {f: i for i, f in enumerate(FEATURE_COLS)}
    coefs    = model.coef_[0]

    print("\n=== COPY INTO MQL5 INPUTS ===")
    print(f"InpLR_B0         = {model.intercept_[0]:.10f}")
    print(f"InpLR_B1_RSI     = {coefs[feat_idx['rsi']]:.10f}")
    print(f"InpLR_B2_ATR     = {coefs[feat_idx['atr']]:.10f}")
    print(f"InpLR_B3_DistMA  = {coefs[feat_idx['dist_ma']]:.10f}")
    print(f"InpLR_B4_DistBB  = {coefs[feat_idx['dist_bb']]:.10f}")
    print(f"InpLR_B5_Hour    = {coefs[feat_idx['hour']]:.10f}")
    print(f"InpLR_B6_RSIDist = {coefs[feat_idx['rsi_dist']]:.10f}")
    print()
    print(f"InpMeanRSI     = {means['rsi']:.10f}")
    print(f"InpStdRSI      = {stds['rsi']:.10f}")
    print(f"InpMeanATR     = {means['atr']:.10f}")
    print(f"InpStdATR      = {stds['atr']:.10f}")
    print(f"InpMeanDistMA  = {means['dist_ma']:.10f}")
    print(f"InpStdDistMA   = {stds['dist_ma']:.10f}")
    print(f"InpMeanDistBB  = {means['dist_bb']:.10f}")
    print(f"InpStdDistBB   = {stds['dist_bb']:.10f}")
    print(f"InpMeanHour    = {means['hour']:.10f}")
    print(f"InpStdHour     = {stds['hour']:.10f}")
    print(f"InpMeanRSIDist = {means['rsi_dist']:.10f}")
    print(f"InpStdRSIDist  = {stds['rsi_dist']:.10f}")

    print(f"\nFiles saved to: {output_path.resolve()}")


if __name__ == "__main__":
    main()