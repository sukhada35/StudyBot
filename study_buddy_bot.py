# ===============================
# Study Buddy Bot - ML Project
# ===============================

# Import Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, r2_score


# ===============================
# Load Dataset
# ===============================

data = pd.read_csv("student_exam_scores.csv")

print("\nDataset Preview")
print(data.head())

print("\nDataset Info")
print(data.info())


# ===============================
# Data Preprocessing
# ===============================

data = data.drop("student_id", axis=1)

print("\nMissing Values")
print(data.isnull().sum())


# ===============================
# Exploratory Data Analysis
# ===============================

plt.figure(figsize=(8,6))
sns.heatmap(data.corr(), annot=True, cmap="coolwarm")
plt.title("Feature Correlation")
plt.show()

plt.scatter(data["hours_studied"], data["exam_score"])
plt.xlabel("Hours Studied")
plt.ylabel("Exam Score")
plt.title("Hours Studied vs Exam Score")
plt.show()


# ===============================
# Feature Selection
# ===============================

X = data[['hours_studied','sleep_hours','attendance_percent','previous_scores']]
y = data['exam_score']


# ===============================
# Train Test Split
# ===============================

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)


# ===============================
# Model 1 : Linear Regression
# ===============================

lr_model = LinearRegression()
lr_model.fit(X_train, y_train)

lr_predictions = lr_model.predict(X_test)

lr_mse = mean_squared_error(y_test, lr_predictions)
lr_r2 = r2_score(y_test, lr_predictions)

print("\nLinear Regression Results")
print("MSE:", lr_mse)
print("R2 Score:", lr_r2)


# ===============================
# Model 2 : Decision Tree
# ===============================

dt_model = DecisionTreeRegressor(random_state=42)
dt_model.fit(X_train, y_train)

dt_predictions = dt_model.predict(X_test)

dt_mse = mean_squared_error(y_test, dt_predictions)
dt_r2 = r2_score(y_test, dt_predictions)

print("\nDecision Tree Results")
print("MSE:", dt_mse)
print("R2 Score:", dt_r2)


# ===============================
# Actual vs Predicted Plot
# ===============================

plt.scatter(y_test, lr_predictions)
plt.xlabel("Actual Scores")
plt.ylabel("Predicted Scores")
plt.title("Actual vs Predicted Exam Scores")
plt.show()


# ===============================
# Feature Importance
# ===============================

importance = dt_model.feature_importances_
features = X.columns

plt.bar(features, importance)
plt.title("Feature Importance")
plt.xlabel("Features")
plt.ylabel("Importance")
plt.show()


# ===============================
# STUDY BUDDY BOT (Chat Style)
# ===============================

print("\n🤖 Hello! I am your Study Buddy Bot.")
print("I will analyze your study habits and suggest a study plan.\n")

print("Let's begin!\n")

hours = float(input("📚 How many hours do you study per day? "))
sleep = float(input("😴 How many hours do you sleep daily? "))
attendance = float(input("🏫 What is your attendance percentage? "))
previous = float(input("📊 What was your previous exam score? "))


user_input = pd.DataFrame([[hours, sleep, attendance, previous]],
                          columns=X.columns)

prediction = lr_model.predict(user_input)
predicted_score = round(prediction[0],2)

print("\n🔍 Analyzing your data...\n")

print("📈 Predicted Exam Score:", predicted_score)


# ===============================
# Performance Category
# ===============================

if predicted_score >= 38:
    category = "Good"
elif predicted_score >= 30:
    category = "Average"
else:
    category = "At Risk"

print("🎯 Performance Level:", category)


# ===============================
# Study Recommendation
# ===============================

print("\n📌 Study Recommendation")

if category == "At Risk":
    print("You should increase study hours and improve attendance.")

elif category == "Average":
    print("Maintain consistency and revise difficult topics.")

else:
    print("Excellent! Keep practicing and revising regularly.")


# ===============================
# STUDY PLAN GENERATION
# ===============================

print("\n📅 Your Personalized Daily Study Plan")

total_study_time = hours

if category == "At Risk":

    concept_learning = total_study_time * 0.6
    revision = total_study_time * 0.25
    practice = total_study_time * 0.15

elif category == "Average":

    concept_learning = total_study_time * 0.5
    revision = total_study_time * 0.3
    practice = total_study_time * 0.2

else:

    concept_learning = total_study_time * 0.4
    revision = total_study_time * 0.35
    practice = total_study_time * 0.25


print("📖 Concept Learning:", round(concept_learning,2), "hours")
print("🔁 Revision:", round(revision,2), "hours")
print("✍ Practice Problems:", round(practice,2), "hours")

print("\n✅ Stay consistent and keep learning!")
print("\n========== END ==========")