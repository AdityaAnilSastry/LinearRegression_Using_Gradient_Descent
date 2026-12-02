# Multiple Linear Regression from Scratch

## Overview
Implemented Multiple Linear Regression using **NumPy and Gradient Descent** from scratch to understand the mathematical foundations of Machine Learning.

The implementation is tested on the Diabetes dataset and validated against Scikit-learn's `LinearRegression()`.

## Dataset
- **Source:** `sklearn.datasets.load_diabetes()`
- **Samples:** 442
- **Features:** 10
- **Train-Test Split:** 70:30

## Mathematical Foundation

### 1. Hypothesis Function

$$
\hat{y} = b + \sum_{j=1}^{n} w_j x_j
$$

### 2. Mean Squared Error (MSE)

$$
J(w,b) = \frac{1}{m}\sum_{i=1}^{m}(y_i-\hat{y}_i)^2
$$

### 3. Gradient Descent Updates

$$
b := b - \alpha \frac{\partial J}{\partial b}
$$

$$
w_j := w_j - \alpha \frac{\partial J}{\partial w_j}
$$

## Technologies Used
- Python
- NumPy
- Scikit-learn
- Jupyter Notebook

## Key Learnings
- Linear Regression and MSE.
- Partial derivatives and gradients.
- Gradient Descent optimization.
- Learning rate and convergence.
- NumPy broadcasting and matrix operations.
- Validating custom implementations against Scikit-learn.

## Validation
Compared the coefficients and intercept obtained through Gradient Descent with Scikit-learn's `LinearRegression()`. Both implementations converged to practically identical values.

## Repository Structure

```text
Linear-Regression/
├── Linear_Regression.ipynb
└── README.md
```

---

**Author:** Aditya
