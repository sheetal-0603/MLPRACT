
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, Lasso
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# Load dataset
data = load_diabetes()
df = pd.DataFrame(data.data, columns=data.feature_names)
df['Target'] = data.target

print(df.head())

# Correlation heatmap
sns.heatmap(df.corr(), annot=True, cmap='coolwarm')
plt.show()

# Split features and target
X = df.drop('Target', axis=1)
y = df['Target']

# Standardize data
X = StandardScaler().fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42)

# Linear Regression
model = LinearRegression()
model.fit(X_train, y_train)
pred = model.predict(X_test)

print("Linear Regression R2:", r2_score(y_test, pred))
print("MSE:", mean_squared_error(y_test, pred))

# Lasso Regression
lasso = Lasso(alpha=0.1)
lasso.fit(X_train, y_train)
pred_lasso = lasso.predict(X_test)

print("Lasso R2:", r2_score(y_test, pred_lasso))
print("Lasso MSE:", mean_squared_error(y_test, pred_lasso))

# Actual vs Predicted Graph
plt.scatter(y_test, pred, label='Linear')
plt.scatter(y_test, pred_lasso, label='Lasso')
plt.xlabel("Actual Values")
plt.ylabel("Predicted Values")
plt.legend()
plt.title("Actual vs Predicted")
plt.show()
