import pandas as pd
df = pd.read_csv("C:/Users/sri/Documents/scratch/machine/churn.csv")
df.columns = df.columns.str.strip()
df = df.dropna()
X = df[["Age", "Salary", "Complaints"]]
y = df["Churn"]
from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print(predictions)

from sklearn.metrics import accuracy_score
print(accuracy_score(y_test, predictions))

import joblib
joblib.dump(model, "churn_model.pkl")

new_customer = [38,42000,4]
new_data = pd.DataFrame({"Age": [38], "Salary": [42000], "Complaints": [4]})
print(model.predict(new_data))
