import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

# 1. Load Data from YBI Foundation GitHub
url = "https://github.com/YBI-Foundation/Dataset/raw/main/Diabetes.csv"
diabetes = pd.read_csv(url)

# 2. Define Features (X) and Target (y)
y = diabetes['diabetes']
X = diabetes[['pregnancies', 'glucose', 'diastolic', 'triceps', 'insulin', 'bmi', 'dpf', 'age']]

# 3. Train Test Split
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=2529)

# 4. Select Model
model = LogisticRegression(max_iter=500)

# 5. Train Model
model.fit(X_train, y_train)

# 6. Predict
y_pred = model.predict(X_test)

# 7. Evaluate
print("Accuracy Score:", accuracy_score(y_test, y_pred))