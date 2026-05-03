import pandas as pd
df = pd.read_csv("C:/Users/sri/Documents/scratch/machine/house_data.csv")
df = df.dropna()
X = df[["Size", "Bedrooms", "Age"]]
y = df["Price"]

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

from sklearn.linear_model import LinearRegression
model = LinearRegression()
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print(predictions)

from sklearn.metrics import mean_absolute_error
print(mean_absolute_error(y_test, predictions))

import joblib
joblib.dump(model, "house_model.pkl")

new_house = [1900,3,7]
new_data = pd.DataFrame({"Size": [1900], "Bedrooms": [3], "Age": [7]})
print(model.predict(new_data))