import numpy as np
from data_pipeline import fetch_and_clean_data
from model import train_normal_equation

def main():
    print("Fetching historical data for SPY...")
    df = fetch_and_clean_data("SPY", "2020-01-01", "2025-01-01")
    
    # Chronological split to prevent look-ahead bias
    split_index = int(len(df) * 0.8)
    train_data = df.iloc[:split_index]
    test_data = df.iloc[split_index:]
    
    features = ['SMA_10', 'SMA_50', 'Volatility_10']
    X_train, y_train = train_data[features], train_data['Target']
    X_test, y_test = test_data[features], test_data['Target']
    
    print(f"Training on {len(train_data)} historical days...")
    weights = train_normal_equation(X_train, y_train)
    
    if weights is None:
        return
        
    print(f"Testing on {len(test_data)} hidden days...")
    
    # Format test matrix and calculate raw mathematical predictions
    X_test_matrix = np.c_[np.ones(len(X_test)), X_test.to_numpy()]
    raw_predictions = np.dot(X_test_matrix, weights)
    
    # Convert continuous predictions into binary Up/Down signals
    binary_predictions = (raw_predictions > 0).astype(int)
    
    # Evaluate backtest
    actual_targets = y_test.to_numpy()
    accuracy = np.sum(binary_predictions == actual_targets) / len(actual_targets)
    
    print("\n--- Final Backtest Results ---")
    print(f"Directional Accuracy: {accuracy * 100:.2f}%")

if __name__ == "__main__":
    main()