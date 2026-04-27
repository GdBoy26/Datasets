import pandas as pd
from sklearn.linear_model import Lasso
from sklearn.preprocessing import LabelEncoder

df = pd.read_csv(input("Enter CSV file path: "))
X, y = df.iloc[:, :-1], df.iloc[:, -1]

X = X.apply(lambda c: LabelEncoder().fit_transform(c) if c.dtype == 'object' else c)

coef = Lasso(alpha=1.0).fit(X, y).coef_
print(coef)