import pandas as pd, numpy as np, matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.svm import SVC
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix

df = pd.read_csv(input("Enter CSV file path: "))
X, y = df.iloc[:, :-1].values, df.iloc[:, -1].values
y = LabelEncoder().fit_transform(y) if y.dtype == 'object' else y

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

scaler = StandardScaler()
X_train, X_test = scaler.fit_transform(X_train), scaler.transform(X_test)

model = SVC(kernel='rbf', gamma=0.001, C=100.0).fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))

plt.figure(figsize=(10,4))
n = int(np.sqrt(X.shape[1]))
for i,(x,p) in enumerate(zip(X_test[:5], y_pred[:5])):
    plt.subplot(1,5,i+1)
    plt.imshow(x.reshape(n,n), cmap='gray')
    plt.title(f'Pred: {p}')
    plt.axis('off')
plt.show()