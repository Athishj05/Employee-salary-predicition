import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

print("EMPLOYEE SALARY PREDICTION")
df = pd.read_csv("E:\\project.athish\\dataset files\\employee data.csv")
print("\nFirst 5 Rows:")
print(df.head())
print("\nDataset Information:")
print(df.info())
print("\nDataset Shape:")
print(df.shape)


# 2. CHECK MISSING VALUES

print("\nMissing Values:")
print(df.isnull().sum())


# 3. REMOVE MISSING VALUES

df = df.dropna()

# 4. SELECT FEATURES AND TARGET

X = df[["YearsExperience"]]
y = df["Salary"]


# 5. TRAIN TEST SPLIT

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.20,random_state=42)
print("\nTraining Data:", X_train.shape)
print("Testing Data:", X_test.shape)


# 6. CREATE MODEL
model = LinearRegression()
# 7. TRAIN MODEL
model.fit(X_train, y_train)
print("\nModel Training Completed!")
# 8. MAKE PREDICTIONS
y_pred = model.predict(X_test)
# 9. MODEL EVALUATION
mae = mean_absolute_error(y_test, y_pred)
mse = mean_squared_error(y_test, y_pred)
rmse = mse ** 0.5
r2 = r2_score(y_test, y_pred)
print("\nMODEL PERFORMANCE")
print("=" * 50)
print("MAE:", mae)
print("MSE:", mse)
print("RMSE:", rmse)
print("R2 Score:", r2)
# 10. ACTUAL VS PREDICTED

result = pd.DataFrame({
    "Actual Salary": y_test.values,
    "Predicted Salary": y_pred
})

print("\nActual vs Predicted Salary:")
print(result)


# 11. VISUALIZATION

plt.figure(figsize=(8, 5))

plt.scatter(X,y,color="blue",label="Actual Salary")
plt.plot(X,model.predict(X),color="red",label="Regression Linear")
plt.xlabel("Years of Experience")
plt.ylabel("Salary")
plt.title("Employee Salary Prediction")
plt.legend()
plt.show()


# 12. PREDICT NEW EMPLOYEE SALARY

experience = 5

new_employee = pd.DataFrame({
    "YearsExperience": [experience]
})

predicted_salary = model.predict(new_employee)

print("\nNEW EMPLOYEE SALARY PREDICTION")
print("Years of Experience:", experience)
print("Predicted Salary:", round(predicted_salary[0], 2))


# 13. SAVE PREDICTIONS

result.to_csv(
    "salary_predictions.csv",
    index=False
)

print("\nPredictions saved successfully!")