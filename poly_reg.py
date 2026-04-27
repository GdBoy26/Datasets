import numpy as np, pandas as pd
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

df = pd.read_csv(input("Enter CSV file path: "))
X, y = df.iloc[:, :-1], df.iloc[:, -1]

X = X.fillna(X.mean())
X = StandardScaler().fit_transform(X)

poly = PolynomialFeatures(3)
X_poly = poly.fit_transform(X)

theta = np.linalg.pinv(X_poly.T @ X_poly) @ X_poly.T @ y
print(theta)