import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, SGDRegressor
from sklearn.metrics import mean_squared_error
import numpy as np
import plotly.graph_objects as go

import streamlit as st
import json

# Importing dataset
data = pd.read_csv('synthetic_data_Simple_Linear.csv')

# Plotting synthetic dataset
plt.scatter(data["x"], data["y"])
plt.xlabel("x")
plt.ylabel("y")
plt.title("Synthetic Simple Linear Dataset")
plt.grid(True, alpha=0.6)
plt.show()

# Prepare X, y
x = data["x"].values.reshape(-1, 1)
y = data["y"].values
n_samples = len(y)

x_train, x_val, y_train, y_val = train_test_split(
    x, y,
    test_size=0.3,    # 30% validation set
    random_state=72,   # For reproducability
    shuffle=True,      # Shuffles the data before splitting, randomizing & prevents bias
)

# Plotting the training and validation sets to confirm split.
# Added markers and alpha for better visibility! :]
plt.scatter(x_train, y_train, label="Training Data", color="blue", marker='o', alpha=0.6)
plt.scatter(x_val, y_val, label="Validation Data", color="red", marker='s', alpha=0.6)
plt.xlabel("feature 'x'")
plt.ylabel("target 'y'")
plt.title("Train-Validation Split")
plt.legend()
plt.grid(True, alpha=0.6)
plt.show()

# Create the model
model = LinearRegression()

# Fit the model to the training data
model.fit(x_train, y_train)

# Using predict() to perform the forward pass. It takes input variables/features and computes predicted outputs.
y_train_pred = model.predict(x_train)   # Making predictions on the training set
y_val_pred = model.predict(x_val)   # Making predictions on the validation set

# Compute min and max for reference line
min_val = min(y_train.min(), y_val.min())
max_val = max(y_train.max(), y_val.max())

# Plotting predicted values against actual values for both training and validation data/sets
plt.scatter(x_train, y_train_pred, label="Training Data", color="blue", marker='o', alpha=0.6)
plt.scatter(x_val, y_val_pred, label="Validation Data", color="red", marker='s', alpha=0.6)
plt.plot([min_val, max_val], [min_val, max_val], 'k--', label="Ideal Prediction")

# Label and plot
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.title("Predicted Values vs Actual Values")
plt.legend()
plt.grid(True, alpha=0.6)
plt.show()

# Calculating the prediction errors for both training and validation sets (residuals)
train_errors = y_train - y_train_pred
val_errors = y_val - y_val_pred

# Calculating the loss using suitable loss function (mean squared error / MSE)
train_loss = mean_squared_error(y_train, y_train_pred)
val_loss = mean_squared_error(y_val, y_val_pred)

print("Training MSE:", train_loss)
print("Validation MSE:", val_loss)

# Plotting the loss values over iterations to examine training process

# Define SGDRegressor
model_sgd = SGDRegressor(max_iter=1000, learning_rate='invscaling', eta0=0.01, random_state=42)

# Storing training loss at each iteration
train_losses = []

# Custom loop to record loss per iteration
for i in range(1, 1001):  # 1000 iterations
    model_sgd.partial_fit(x_train, y_train)
    y_train_pred_iter = model_sgd.predict(x_train)
    train_losses.append(mean_squared_error(y_train, y_train_pred_iter))

# Plotting training loss
plt.plot(train_losses, color='blue')
plt.xlabel("Iteration")
plt.ylabel("Training MSE")
plt.title("Training Loss Over Iterations")
plt.grid(True, alpha=0.6)
plt.show()

# Loss Function (Computes MSE)
# MSE = (1/n) * Σ (y_true - y_pred)^2
def mse_loss(y, y_pred):
    return np.mean((y - y_pred)**2)

# Batch Gradient Descent
# Uses all data points to compute gradient at every iteration
def batch_gd(x, y, lr=0.0001, n_iters=200):
    x = x.flatten()     # Ensures 1D attay for scalar multiplication
    w = np.random.randn()   # weight (slope)
    b = 0.0   # bias (intercept)
    losses = []     # Stores loss history

    # Number of training samples
    n = len(y)  

    for _ in range(n_iters):
        # Forward pass used to compute predicted y values
        y_pred = w * x + b

        # Calculate current loss        
        loss = mse_loss(y, y_pred)
        losses.append(loss)
        
        # Calculate analytical gradients of MSE loss
        dw = -(2/n) * np.sum(x * (y - y_pred))
        db = -(2/n) * np.sum(y - y_pred)
        
        # Update parameters
        w -= lr * dw
        b -= lr * db

    return losses

# Mini-Batch Gradient Descent
# Calculates gradients on randomly selected mini-batches per iteration
def mini_batch_gd(x, y, lr=0.0001, n_iters=200, batch_size=16):
    x = x.flatten()
    w = np.random.randn()
    b = 0.0
    losses = []

    n = len(y)

    for _ in range(n_iters):
        # Randomly sample a subset of indices
        idx = np.random.choice(n, batch_size, replace=False)
        xb = x[idx]
        yb = y[idx]
        
        # Calculate full-dataset loss for monitoring
        y_pred_full = w * x + b
        loss = mse_loss(y, y_pred_full)
        losses.append(loss)
        
        # Calculate predictions on mini-batch
        y_pred_batch = w * xb + b
        
        # Calculate mini-batch gradients
        dw = -(2/batch_size) * np.sum(xb * (yb - y_pred_batch))
        db = -(2/batch_size) * np.sum(yb - y_pred_batch)

        w -= lr * dw
        b -= lr * db

    return losses

# Stochastic Gradient Descent (SGD)
# Updates parameters using only one randomly selected data point per iteration
def sgd(x, y, lr=0.0001, n_iters=200):
    x = x.flatten()
    w = np.random.randn()
    b = 0.0
    losses = []

    n = len(y)

    for _ in range(n_iters):
         # Randomly pick one training example
        idx = np.random.randint(n)
        xi = x[idx]
        yi = y[idx]
        
        # Calculate loss on full dataset for tracking
        y_pred_full = w * x + b
        loss = mse_loss(y, y_pred_full)
        losses.append(loss)
        
        # Calculate prediction for selected sample
        y_pred_i = w * xi + b
        dw = -2 * xi * (yi - y_pred_i)
        db = -2 * (yi - y_pred_i)

        w -= lr * dw
        b -= lr * db

    return losses

# Calculate the loss trajectories for batch, mini-batch, and stochastic GD
loss_batch = batch_gd(x, y)
loss_minibatch = mini_batch_gd(x, y)
loss_sgd = sgd(x, y)

# Plot Loss Curves for Comparison
plt.figure(figsize=(10, 6))

plt.plot(loss_batch, label="Batch GD", linewidth=2) # Batch GD
plt.plot(loss_minibatch, label="Mini-Batch GD", linewidth=2) # Mini-batch GD
plt.plot(loss_sgd, label="Stochastic GD", linewidth=1) # Stochastic GD

# Plot details
plt.title("Loss Curve Comparison: Batch vs Mini-Batch vs Stochastic GD")
plt.xlabel("Iteration")
plt.ylabel("Loss (MSE)")
plt.grid(True, alpha=0.4)
plt.legend()
plt.show()

# Compute Analytical Gradients
def compute_gradients(x, y, w, b):
    # Returns the exact gradients of MSE loss w.r.t w and b
    n = len(y)
    y_pred = w * x + b  # prediction
    error = y - y_pred  # error vector
    
    # Analytical gradiants
    dw = -(2/n) * np.sum(x * error)
    db = -(2/n) * np.sum(error)
    
    return dw, db

# Numerical Gradient Approximation
# Uses finite differences to approximate the gradient
def numerical_gradient(x, y, w, b, eps=1e-6):
    # Loss function
    def loss(w, b):
        y_pred = w * x + b
        return np.mean((y - y_pred)**2)
    
    # Numerical dw
    dw = (loss(w + eps, b) - loss(w - eps, b)) / (2 * eps)
    
    # Numerical db
    db = (loss(w, b + eps) - loss(w, b - eps)) / (2 * eps)
    
    return dw, db

# Gradient Check to compare analytical vs numerical grandients
def gradient_check(x, y, w, b):
    dw_analytic, db_analytic = compute_gradients(x, y, w, b)
    dw_num, db_num = numerical_gradient(x, y, w, b)
    
    print("Analytical dw:", dw_analytic)
    print("Numerical dw: ", dw_num)
    print("Difference dw:", abs(dw_analytic - dw_num))
    
    print("\nAnalytical db:", db_analytic)
    print("Numerical db: ", db_num)
    print("Difference db:", abs(db_analytic - db_num))
   
# Gradient check with example parameters
gradient_check(x, y, w=0.5, b=0.1)

# Batch GD with Gradient Tracking
def batch_gd_with_gradients(x, y, lr=0.0001, n_iters=200):
    x = x.flatten()
    w = np.random.randn()
    b = 0.0
    
    # Store gradient history
    grad_w_history = []
    grad_b_history = []
    
    for _ in range(n_iters):
        # forward pass
        y_pred = w * x + b
        error = y - y_pred
        n = len(y)
        
        # Compute gradients
        dw = -(2/n) * np.sum(x * error)
        db = -(2/n) * np.sum(error)
        
        # Track gradients
        grad_w_history.append(dw)
        grad_b_history.append(db)

        # Update parameters
        w -= lr * dw
        b -= lr * db
    
    return grad_w_history, grad_b_history

# Calculate gradients over iterations
grad_w, grad_b = batch_gd_with_gradients(x, y)

# Plot gradients
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(grad_w)
plt.title("Gradient ∂L/∂w over Iterations")
plt.xlabel("Iteration")
plt.ylabel("dw")
plt.grid(True, alpha=0.4)

plt.subplot(1,2,2)
plt.plot(grad_b)
plt.title("Gradient ∂L/∂b over Iterations")
plt.xlabel("Iteration")
plt.ylabel("db")
plt.grid(True, alpha=0.4)

plt.tight_layout()
plt.show()

def compute_gradients(x, y, w, b):
    n = len(y)
    y_pred = w * x + b
    error = y - y_pred
    
    dw = -(2/n) * np.sum(x * error)
    db = -(2/n) * np.sum(error)
    
    return dw, db

# Gradient Descent with Parameter Tracking
def gradient_descent_with_tracking(x, y, lr=0.0001, n_iters=200):
    x = x.flatten()
    w = np.random.randn()
    b = 0.0
    
    # History lists to keep track of parameters
    grad_w_history = []
    grad_b_history = []
    w_history = []
    b_history = []
    
    for _ in range(n_iters):
        dw, db = compute_gradients(x, y, w, b)
        
        # Track gradients and parameters via appending
        grad_w_history.append(dw)
        grad_b_history.append(db)
        w_history.append(w)
        b_history.append(b)
        
        # Update parameters
        w -= lr * dw
        b -= lr * db
    
    return grad_w_history, grad_b_history, w_history, b_history

# Run GD tracking
grad_w, grad_b, w_hist, b_hist = gradient_descent_with_tracking(x, y)

# Print iteration info
for i in [0, 1, 2, 5, 10, 50, 100, 199]:
    print(f"Iter {i:3d} | dw = {grad_w[i]:.6f} | db = {grad_b[i]:.6f}")

# Plot Gradients and Parameters
plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(grad_w)
plt.title("Gradient ∂L/∂w Over Iterations")
plt.xlabel("Iteration")
plt.ylabel("dw")
plt.ylabel("dw")
plt.grid(True, alpha=0.4)

plt.subplot(1,2,2)
plt.plot(grad_b)
plt.title("Gradient ∂L/∂b Over Iterations")
plt.xlabel("Iteration")
plt.ylabel("db")
plt.grid(True, alpha=0.4)

plt.tight_layout()
plt.show()

plt.figure(figsize=(12,5))

plt.subplot(1,2,1)
plt.plot(w_hist)
plt.title("Parameter w Over Iterations")
plt.xlabel("Iteration")
plt.ylabel("w")
plt.grid(True, alpha=0.4)

plt.subplot(1,2,2)
plt.plot(b_hist)
plt.title("Parameter b Over Iterations")
plt.xlabel("Iteration")
plt.ylabel("b")
plt.grid(True, alpha=0.4)

plt.tight_layout()
plt.show()

# Gradient Explosion Safe Example
# Generate synthetic data
x = np.linspace(1000, 5000, 100)
y = 3 * x + 10 + np.random.randn(100) * 500

# Safe gradient computation to prevent overflow
def compute_gradients_safe(x, y, w, b):
    n = len(y)

    # Compute prediction safely
    y_pred = w * x + b
    y_pred = np.clip(y_pred, -1e100, 1e100)

    # Compute error safely
    error = y - y_pred
    error = np.clip(error, -1e100, 1e100)

    # Compute gradients safely
    dw = -(2/n) * np.sum(x * error)
    db = -(2/n) * np.sum(error)

    return dw, db

# Gradient Descent with Safe Updates (Demo Exploding Gradients)
def exploding_gd_safe(x, y, lr=0.01, n_iters=50, w0=1000.0, b0=500.0):
    w = w0
    b = b0

    w_hist, b_hist, loss_hist = [], [], []

    for _ in range(n_iters):
        y_pred = w * x + b
        error = y - y_pred
        # Logarithmic loss to better visualize large values
        loss = np.log1p(np.mean(error * error))

        dw, db = compute_gradients_safe(x, y, w, b)

        # Track parameters and loss
        w_hist.append(w)
        b_hist.append(b)
        loss_hist.append(loss)

        w -= lr * dw
        b -= lr * db

    return w_hist, b_hist, loss_hist

# Run exploding GD demo
w_hist, b_hist, loss_hist = exploding_gd_safe(x, y)

# Plot loss trajectory
plt.figure(figsize=(8,5))
plt.plot(loss_hist)
plt.title("Loss Explosion Over Iterations")
plt.xlabel("Iteration")
plt.ylabel("Loss")
plt.grid(True, alpha=0.4)
plt.show()

# Plot parameter trajectories
plt.figure(figsize=(12,5))
plt.subplot(1,2,1)
plt.plot(w_hist)
plt.title("w Trajectory (Exploding)")
plt.xlabel("Iteration")
plt.ylabel("w")
plt.grid(True, alpha=0.4)

plt.subplot(1,2,2)
plt.plot(b_hist)
plt.title("b Trajectory (Exploding)")
plt.xlabel("Iteration")
plt.ylabel("b")
plt.grid(True, alpha=0.4)

plt.tight_layout()
plt.show()

# Parameter path in 2D
plt.figure(figsize=(6,6))
plt.plot(w_hist, b_hist, marker='o')
plt.title("Parameter Path Under Gradient Explosion")
plt.xlabel("w")
plt.ylabel("b")
plt.grid(True, alpha=0.4)
plt.show() 





# ---------------------------------------------------------
# Data loading custom CSV file
# ---------------------------------------------------------

@st.cache_data
def load_data():
    return pd.read_csv("synthetic_data_Simple_Linear.csv")

# ---------------------------------------------------------
# Streamlit app
# ---------------------------------------------------------

st.set_page_config(page_title="Linear Regression & GD Lab", layout="wide")
st.title("📈 Linear Regression & Gradient Descent Lab")

data = load_data()

with st.sidebar:
    st.header("Synthetic Dataset Details")

    st.markdown("""
    **Using the provided Synthetic Dataset Generator (Dr. Artzi)**  
    The dataset was generated with the following parameters:

    - **Regression Type:** Simple Linear  
    - **Number of Samples:** 100  
    - **Noise Level (Std Dev):** 2.10  
    - **Random Seed:** 65  
    - **Slope (m):** 3.00  
    - **Intercept (b):** 1.50  
    - **X min:** 0.00  
    - **X max:** 10.00  
    """)
    
# Prepare features and target
x = data["x"].values.reshape(-1, 1)
y = data["y"].values

# Train-validation split
x_train, x_val, y_train, y_val = train_test_split(
    x, y, test_size=0.3, random_state=72, shuffle=True
)

# Define tabs for different sections
tabs = st.tabs([
    "Dataset & Split",
    "Closed-form Linear Regression",
    "SGDRegressor Loss",
    "Custom GD Comparison",
    "Gradient Internals",
    "Gradient Explosion Demo",
])

# ---------------------------------------------------------
# Tab 1: Dataset & Split
# ---------------------------------------------------------
with tabs[0]:
    st.subheader("Dataset Preview")
    st.dataframe(data.head())

    st.subheader("Synthetic Simple Linear Dataset")
    fig, ax = plt.subplots()
    ax.scatter(data["x"], data["y"])
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Synthetic Simple Linear Dataset")
    ax.grid(True, alpha=0.6)
    st.pyplot(fig)

    st.subheader("Train-Validation Split")
    fig2, ax2 = plt.subplots()
    ax2.scatter(x_train, y_train, label="Training Data", color="blue", marker='o', alpha=0.6)
    ax2.scatter(x_val, y_val, label="Validation Data", color="red", marker='s', alpha=0.6)
    ax2.set_xlabel("feature 'x'")
    ax2.set_ylabel("target 'y'")
    ax2.set_title("Train-Validation Split")
    ax2.legend()
    ax2.grid(True, alpha=0.6)
    st.pyplot(fig2)

# ---------------------------------------------------------
# Tab 2: Closed-form Linear Regression
# ---------------------------------------------------------
with tabs[1]:
    st.subheader("Closed-form Linear Regression (sklearn LinearRegression)")
    
    # Fit model
    model = LinearRegression()
    model.fit(x_train, y_train)

    # Predictions
    y_train_pred = model.predict(x_train)
    y_val_pred = model.predict(x_val)

    # Compute MSE
    train_loss = mean_squared_error(y_train, y_train_pred)
    val_loss = mean_squared_error(y_val, y_val_pred)

    st.write(f"**Training MSE:** {train_loss:.4f}")
    st.write(f"**Validation MSE:** {val_loss:.4f}")

    # Plot predicted vs actual
    min_val = min(y_train.min(), y_val.min())
    max_val = max(y_train.max(), y_val.max())

    fig3, ax3 = plt.subplots()
    ax3.scatter(y_train, y_train_pred, label="Training Data", color="blue", marker='o', alpha=0.6)
    ax3.scatter(y_val, y_val_pred, label="Validation Data", color="red", marker='s', alpha=0.6)
    ax3.plot([min_val, max_val], [min_val, max_val], 'k--', label="Ideal Prediction")
    ax3.set_xlabel("Actual Values")
    ax3.set_ylabel("Predicted Values")
    ax3.set_title("Predicted Values vs Actual Values")
    ax3.legend()
    ax3.grid(True, alpha=0.6)
    st.pyplot(fig3)

# ---------------------------------------------------------
# Tab 3: SGDRegressor Loss
# ---------------------------------------------------------
with tabs[2]:
    st.subheader("SGDRegressor Training Loss Over Iterations")
    
    # User-defined parameters
    max_iter = st.slider("Iterations", min_value=100, max_value=2000, value=1000, step=100)
    eta0 = st.number_input("Initial learning rate (eta0)", value=0.01, format="%.5f")

    # Initialize SGDRegressor with warm_start to allow iteration-by-iteration fitting
    model_sgd = SGDRegressor(
        max_iter=1,
        learning_rate="invscaling",
        eta0=eta0,
        random_state=42,
        warm_start=True,
    )

    # Track MSE loss per iteration
    train_losses = []
    for _ in range(1, max_iter + 1):
        model_sgd.partial_fit(x_train, y_train)
        y_train_pred_iter = model_sgd.predict(x_train)
        train_losses.append(mean_squared_error(y_train, y_train_pred_iter))

    # Plot training loss
    fig4, ax4 = plt.subplots()
    ax4.plot(train_losses, color="blue")
    ax4.set_xlabel("Iteration")
    ax4.set_ylabel("Training MSE")
    ax4.set_title("Training Loss Over Iterations (SGDRegressor)")
    ax4.grid(True, alpha=0.6)
    st.pyplot(fig4)

# ---------------------------------------------------------
# Tab 4: Custom GD Comparison
# ---------------------------------------------------------
with tabs[3]:
    st.subheader("Custom Gradient Descent Variants")

    # User-defined parameters
    lr = st.number_input("Learning rate", value=0.0001, format="%.6f")
    n_iters = st.slider("Iterations", min_value=50, max_value=1000, value=200, step=50)
    batch_size = st.slider("Mini-batch size", min_value=4, max_value=64, value=16, step=4)
    
    # Run GD variants
    loss_batch = batch_gd(x, y, lr=lr, n_iters=n_iters)
    loss_minibatch = mini_batch_gd(x, y, lr=lr, n_iters=n_iters, batch_size=batch_size)
    loss_sgd = sgd(x, y, lr=lr, n_iters=n_iters)

    # Plot loss comparison
    fig5, ax5 = plt.subplots(figsize=(8, 5))
    ax5.plot(loss_batch, label="Batch GD", linewidth=2)
    ax5.plot(loss_minibatch, label="Mini-Batch GD", linewidth=2)
    ax5.plot(loss_sgd, label="Stochastic GD", linewidth=1)
    ax5.set_title("Loss Curve Comparison: Batch vs Mini-Batch vs Stochastic GD")
    ax5.set_xlabel("Iteration")
    ax5.set_ylabel("Loss (MSE)")
    ax5.grid(True, alpha=0.4)
    ax5.legend()
    st.pyplot(fig5)

# ---------------------------------------------------------
# Tab 5: Gradient Internals
# ---------------------------------------------------------
with tabs[4]:
    st.subheader("Gradient Checking")

    # Inputs for gradient check
    w0 = st.number_input("Initial w for gradient check", value=0.5)
    b0 = st.number_input("Initial b for gradient check", value=0.1)
    eps = st.number_input("Epsilon for numerical gradient", value=1e-6, format="%.1e")

    if st.button("Run Gradient Check"):
        gc = gradient_check(x.flatten(), y, w0, b0)
        st.write("**dw (analytic):**", gc["dw_analytic"])
        st.write("**dw (numeric):**", gc["dw_num"])
        st.write("**|dw diff|:**", gc["dw_diff"])
        st.write("---")
        st.write("**db (analytic):**", gc["db_analytic"])
        st.write("**db (numeric):**", gc["db_num"])
        st.write("**|db diff|:**", gc["db_diff"])

    st.subheader("Gradient & Parameter Trajectories")
    
    # Parameters for GD tracking
    lr_gd = st.number_input("Learning rate (GD tracking)", value=0.0001, format="%.6f")
    n_iters_gd = st.slider("Iterations (GD tracking)", min_value=50, max_value=1000, value=200, step=50)

    # Run gradient descent with tracking
    grad_w, grad_b, w_hist, b_hist = gradient_descent_with_tracking(x, y, lr=lr_gd, n_iters=n_iters_gd)

    # Plot gradients
    fig6, (ax6a, ax6b) = plt.subplots(1, 2, figsize=(10, 4))
    ax6a.plot(grad_w)
    ax6a.set_title("Gradient ∂L/∂w Over Iterations")
    ax6a.set_xlabel("Iteration")
    ax6a.set_ylabel("dw")
    ax6a.grid(True, alpha=0.4)

    ax6b.plot(grad_b)
    ax6b.set_title("Gradient ∂L/∂b Over Iterations")
    ax6b.set_xlabel("Iteration")
    ax6b.set_ylabel("db")
    ax6b.grid(True, alpha=0.4)

    st.pyplot(fig6)
   
   # Plot parameters
    fig7, (ax7a, ax7b) = plt.subplots(1, 2, figsize=(10, 4))
    ax7a.plot(w_hist)
    ax7a.set_title("Parameter w Over Iterations")
    ax7a.set_xlabel("Iteration")
    ax7a.set_ylabel("w")
    ax7a.grid(True, alpha=0.4)

    ax7b.plot(b_hist)
    ax7b.set_title("Parameter b Over Iterations")
    ax7b.set_xlabel("Iteration")
    ax7b.set_ylabel("b")
    ax7b.grid(True, alpha=0.4)

    st.pyplot(fig7)

# ---------------------------------------------------------
# Tab 6: Gradient Explosion Demo
# ---------------------------------------------------------
with tabs[5]:
    st.subheader("Gradient Explosion Demo (Safe)")

    # User inputs for synthetic data
    n_points = st.slider("Number of points", min_value=50, max_value=500, value=100, step=50)
    x_expl = np.linspace(1000, 5000, n_points)
    noise_scale = st.number_input("Noise scale", value=500.0)
    y_expl = 3 * x_expl + 10 + np.random.randn(n_points) * noise_scale
   
   # User-defined GD parameters
    lr_expl = st.number_input("Learning rate (exploding GD)", value=0.01, format="%.4f")
    n_iters_expl = st.slider("Iterations (exploding GD)", min_value=10, max_value=200, value=50, step=10)
    w0_expl = st.number_input("Initial w", value=1000.0)
    b0_expl = st.number_input("Initial b", value=500.0)

    # Run safe gradient descent
    w_hist_expl, b_hist_expl, loss_hist_expl = exploding_gd_safe(
        x_expl, y_expl, lr=lr_expl, n_iters=n_iters_expl, w0=w0_expl, b0=b0_expl
    )

    # Plot loss
    fig8, ax8 = plt.subplots()
    ax8.plot(loss_hist_expl)
    ax8.set_title("Loss Explosion Over Iterations")
    ax8.set_xlabel("Iteration")
    ax8.set_ylabel("Loss")
    ax8.grid(True, alpha=0.4)
    st.pyplot(fig8)

    # Plot parameter trajectories
    fig9, (ax9a, ax9b) = plt.subplots(1, 2, figsize=(10, 4))
    ax9a.plot(w_hist_expl)
    ax9a.set_title("w Trajectory (Exploding)")
    ax9a.set_xlabel("Iteration")
    ax9a.set_ylabel("w")
    ax9a.grid(True, alpha=0.4)

    ax9b.plot(b_hist_expl)
    ax9b.set_title("b Trajectory (Exploding)")
    ax9b.set_xlabel("Iteration")
    ax9b.set_ylabel("b")
    ax9b.grid(True, alpha=0.4)

    st.pyplot(fig9)
    
    # Plot 2D path of parameters
    fig10, ax10 = plt.subplots(figsize=(5, 5))
    ax10.plot(w_hist_expl, b_hist_expl, marker="o")
    ax10.set_title("Parameter Path Under Gradient Explosion")
    ax10.set_xlabel("w")
    ax10.set_ylabel("b")
    ax10.grid(True, alpha=0.4)
    st.pyplot(fig10)