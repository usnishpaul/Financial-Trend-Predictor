# Quantitative Financial Trend Predictor

An algorithmic approach to market direction prediction. Rather than utilizing high-level, black-box machine learning libraries like `scikit-learn`, this project implements the **Ordinary Least Squares (OLS) Normal Equation** entirely from scratch using pure linear algebra and multidimensional array operations.

## Technical Focus
This project bridges standard computer science with quantitative finance, focusing on:
* **Algorithmic Math:** Solving for the global minimum mathematically via `Beta = (X^T X)^-1 X^T y` rather than relying on iterative gradient descent approximations.
* **Vectorization:** Utilizing C-optimized backend operations via NumPy to handle matrix multiplications and inversions efficiently `O(n^3)`.
* **Data Pipelines:** Engineering historical financial signals (moving averages, volatility) and handling asynchronous time-series alignment utilizing Pandas.

## Project Structure
* `data_pipeline.py`: Ingests raw data via Yahoo Finance API, manages chronological shifting to prevent look-ahead bias, and isolates target matrices.
* `model.py`: The core mathematical engine. Pre-processes the target vector and feature matrix, appends intercept variables, and handles singular matrix exceptions during inversion.
* `main.py`: Orchestrates an 80/20 chronological Train/Test split and executes the final backtest to evaluate directional accuracy against hidden market data.

## Installation & Execution
Ensure you have Python 3 installed, then clone the repository and install the required dependencies:

```bash
git clone <your-repo-link>
cd financial-trend-predictor
pip install -r requirements.txt
python main.py