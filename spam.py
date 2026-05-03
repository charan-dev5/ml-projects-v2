import pandas as pd
df = pd.read_csv("C:/Users/sri/Documents/scratch/machine/spam.csv")
df.columns = df.columns.str.strip()
df = df.dropna()
X = df["text"]
y = df["label"]
from sklearn.feature_extraction.text import CountVectorizer
vectorizer = CountVectorizer()
X = vectorizer.fit_transform(X)

from sklearn.model_selection import train_test_split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

from sklearn.ensemble import RandomForestClassifier
model = RandomForestClassifier(n_estimators=100)
model.fit(X_train, y_train)
predictions = model.predict(X_test)
print(predictions)

from sklearn.metrics import accuracy_score
print(accuracy_score(y_test, predictions))

new_email = ["Free prize click here now"]
new_data = vectorizer.transform(new_email)
print(model.predict(new_data))
