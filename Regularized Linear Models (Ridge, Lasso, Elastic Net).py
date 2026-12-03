
import matplotlib.pyplot as plt
from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split
from sklearn.linear_model import Ridge, Lasso, ElasticNet
from sklearn.metrics import mean_squared_error, r2_score

# Generate dataset
X, y = make_regression(n_samples=100, n_features=10, noise=0.1, random_state=42)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Train models
models = {
    'Ridge': Ridge(),
    'Lasso': Lasso(alpha=0.1),
    'ElasticNet': ElasticNet(alpha=0.1)
}

# Evaluate models
for name, model in models.items():
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    print(name, "MSE:", mean_squared_error(y_test, pred),
          "R2:", r2_score(y_test, pred))
    plt.plot(pred, label=name)

# Plot predictions
plt.plot(y_test, label='Actual')
plt.legend()
plt.title("Regression Predictions")
plt.show()
