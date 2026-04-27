import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier, AdaBoostClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

df = pd.read_csv(input("Enter CSV file path: "))
X, y = pd.get_dummies(df.iloc[:, :-1]), df.iloc[:, -1]
y = LabelEncoder().fit_transform(y) if y.dtype == 'object' else y

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

models = {
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(random_state=42),
    "Bagging": BaggingClassifier(DecisionTreeClassifier(), random_state=42),
    "Boosting": AdaBoostClassifier(DecisionTreeClassifier(), random_state=42),
    "Stacking": StackingClassifier(
        estimators=[('dt', DecisionTreeClassifier(random_state=42)), ('svc', SVC(probability=True, random_state=42))],
        final_estimator=LogisticRegression()
    )
}

for name, model in models.items():
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    print(f"{name} - Accuracy: {accuracy_score(y_test, y_pred):.4f}, Precision: {precision_score(y_test, y_pred, average='macro'):.4f}, Recall: {recall_score(y_test, y_pred, average='macro'):.4f}, F1 Score: {f1_score(y_test, y_pred, average='macro'):.4f}")