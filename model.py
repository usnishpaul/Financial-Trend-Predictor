import numpy as np

def train_normal_equation(X_df, y_df):
    """Solves for optimal linear weights using exact matrix inversion."""
    # Convert to multidimensional C-contiguous arrays
    X_matrix = X_df.to_numpy()
    y_vector = y_df.to_numpy()
    
    # Prepend a column of 1s to act as the Intercept (Bias)
    X_matrix = np.c_[np.ones(len(X_matrix)), X_matrix]
    
    # Execute Normal Equation: Beta = (X^T * X)^(-1) * X^T * y
    X_T = X_matrix.T
    X_T_X = np.dot(X_T, X_matrix)
    
    try:
        X_T_X_inv = np.linalg.inv(X_T_X)
    except np.linalg.LinAlgError:
        print("Error: Singular Matrix. Features are perfectly correlated.")
        return None
        
    X_T_y = np.dot(X_T, y_vector)
    optimal_weights = np.dot(X_T_X_inv, X_T_y)
    
    return optimal_weights