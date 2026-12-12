import json
import os


notebook = {
    "cells": [],
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10.0"}
    },
    "nbformat": 4,
    "nbformat_minor": 2,
}


def add_markdown(text):
    notebook["cells"].append({
        "cell_type": "markdown",
        "metadata": {},
        "source": [line + "\n" for line in text.strip().split("\n")],
    })


def add_code(text):
    notebook["cells"].append({
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [line + "\n" for line in text.strip().split("\n")],
    })


add_markdown("""# Employee Salary Analysis & Compensation Modeling

**Internship Project | Software Solutions and Services Patna**  
**Author:** Rahul Dhankhar  
**Education:** B.Tech CSE (AI & ML), Geeta University, Panipat  
**Project period:** 4th Semester Summer Internship | Currently in 6th Semester

This notebook performs end-to-end salary data cleaning, exploratory analysis, and predictive modeling.""")

add_code("""import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

sns.set_theme(style="whitegrid", palette="muted")
df_raw = pd.read_csv("employee_salary_data.csv")
print(f"Loaded {len(df_raw)} records")
display(df_raw.head())""")

add_markdown("""## 1. Data Cleaning

- Remove duplicate employee records
- Standardize location and department text
- Fill missing education values with the most common value
- Fill missing salaries using experience-and-education medians
- Remove salary outliers using the IQR rule""")

add_code("""df_clean = df_raw.drop_duplicates().copy()

df_clean["Location"] = df_clean["Location"].astype(str).str.strip().str.title()
df_clean["Location"] = df_clean["Location"].replace({"Delhi Ncr": "Delhi NCR"})
df_clean["Department"] = df_clean["Department"].astype(str).str.strip().str.title()

df_clean["Education_Level"] = df_clean["Education_Level"].fillna(df_clean["Education_Level"].mode()[0])
df_clean["Base_Salary_INR"] = df_clean.groupby(
    ["Years_of_Experience", "Education_Level"]
)["Base_Salary_INR"].transform(lambda values: values.fillna(values.median()))
df_clean["Base_Salary_INR"] = df_clean["Base_Salary_INR"].fillna(df_clean["Base_Salary_INR"].median())

q1 = df_clean["Base_Salary_INR"].quantile(0.25)
q3 = df_clean["Base_Salary_INR"].quantile(0.75)
iqr = q3 - q1
upper_bound = q3 + 1.5 * iqr
df_clean = df_clean[
    (df_clean["Base_Salary_INR"] >= 300000)
    & (df_clean["Base_Salary_INR"] <= upper_bound)
].copy()

print(f"Clean dataset: {len(df_clean)} records")
df_clean.isna().sum()""")

add_markdown("""## 2. Salary Distribution""")

add_code("""fig, ax = plt.subplots(1, 2, figsize=(15, 5))
sns.histplot(df_clean["Base_Salary_INR"] / 100000, bins=30, kde=True, ax=ax[0])
ax[0].set_title("Salary Distribution")
ax[0].set_xlabel("Salary (Lakhs INR)")
sns.boxplot(x=df_clean["Base_Salary_INR"] / 100000, ax=ax[1], color="#4ca5b5")
ax[1].set_title("Salary Boxplot")
ax[1].set_xlabel("Salary (Lakhs INR)")
plt.tight_layout()
plt.show()""")

add_markdown("""## 3. Salary by Department and Location""")

add_code("""order = df_clean.groupby("Department")["Base_Salary_INR"].median().sort_values(ascending=False).index
plt.figure(figsize=(13, 5))
sns.boxplot(
    data=df_clean,
    x="Department",
    y=df_clean["Base_Salary_INR"] / 100000,
    order=order,
)
plt.xticks(rotation=20)
plt.title("Base Salary by Department")
plt.ylabel("Salary (Lakhs INR)")
plt.tight_layout()
plt.show()

loc_salary = df_clean.groupby("Location")["Base_Salary_INR"].mean().sort_values(ascending=False) / 100000
loc_salary.plot(kind="bar", figsize=(12, 5), color="#4c78a8")
plt.title("Average Salary by Location")
plt.ylabel("Average Salary (Lakhs INR)")
plt.xticks(rotation=20)
plt.tight_layout()
plt.show()""")

add_markdown("""## 4. Experience and Education Analysis""")

add_code("""fig, ax = plt.subplots(1, 2, figsize=(15, 5))
sns.regplot(
    data=df_clean,
    x="Years_of_Experience",
    y=df_clean["Base_Salary_INR"] / 100000,
    scatter_kws={"alpha": 0.35},
    ax=ax[0],
)
ax[0].set_title("Experience vs Salary")
ax[0].set_ylabel("Salary (Lakhs INR)")
sns.barplot(
    data=df_clean,
    x="Education_Level",
    y=df_clean["Base_Salary_INR"] / 100000,
    order=["Bachelor's", "Master's", "PhD"],
    ax=ax[1],
)
ax[1].set_title("Average Salary by Education")
ax[1].set_ylabel("Salary (Lakhs INR)")
plt.tight_layout()
plt.show()""")

add_markdown("""## 5. Correlation and Bonus Alignment""")

add_code("""num_cols = ["Age", "Years_of_Experience", "Performance_Rating", "Base_Salary_INR", "Bonus_INR"]
plt.figure(figsize=(9, 6))
sns.heatmap(df_clean[num_cols].corr(), annot=True, fmt=".2f", cmap="Blues")
plt.title("Numeric Feature Correlation")
plt.tight_layout()
plt.show()

bonus_by_rating = df_clean.groupby("Performance_Rating")["Bonus_INR"].mean() / 100000
bonus_by_rating.plot(kind="bar", figsize=(9, 4), color="#59a14f")
plt.title("Average Bonus by Performance Rating")
plt.xlabel("Performance Rating")
plt.ylabel("Bonus (Lakhs INR)")
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()""")

add_markdown("""## 6. Predictive Salary Modeling""")

add_code("""features = ["Age", "Years_of_Experience", "Performance_Rating", "Department", "Education_Level", "Location", "Job_Title"]
X = pd.get_dummies(df_clean[features], drop_first=True)
y = df_clean["Base_Salary_INR"]

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

linear_model = LinearRegression()
linear_model.fit(X_train, y_train)
linear_pred = linear_model.predict(X_test)

forest_model = RandomForestRegressor(n_estimators=100, random_state=42)
forest_model.fit(X_train, y_train)
forest_pred = forest_model.predict(X_test)

results = pd.DataFrame({
    "Model": ["Linear Regression", "Random Forest"],
    "R2": [r2_score(y_test, linear_pred), r2_score(y_test, forest_pred)],
    "MAE": [mean_absolute_error(y_test, linear_pred), mean_absolute_error(y_test, forest_pred)],
    "RMSE": [np.sqrt(mean_squared_error(y_test, linear_pred)), np.sqrt(mean_squared_error(y_test, forest_pred))],
})
print(results.to_string(index=False))""")

add_code("""importances = pd.Series(forest_model.feature_importances_, index=X.columns).sort_values(ascending=False).head(10)
importances.plot(kind="barh", figsize=(10, 5), color="#2ca02c")
plt.gca().invert_yaxis()
plt.title("Top Salary Predictors")
plt.xlabel("Relative Importance")
plt.tight_layout()
plt.show()

plt.figure(figsize=(7, 5))
plt.scatter(y_test / 100000, forest_pred / 100000, alpha=0.6)
plt.plot([y_test.min() / 100000, y_test.max() / 100000],
         [y_test.min() / 100000, y_test.max() / 100000], "r--")
plt.xlabel("Actual Salary (Lakhs INR)")
plt.ylabel("Predicted Salary (Lakhs INR)")
plt.title("Actual vs Predicted Salary")
plt.tight_layout()
plt.show()""")

add_markdown("""## 7. Conclusion

The analysis provides a reproducible view of salary patterns across departments, experience levels, education, locations, and performance ratings. The random forest model offers a practical salary benchmark for HR planning and candidate evaluation.

Completed as part of a 4th Semester Summer Internship at Software Solutions and Services, Patna.""")

out_path = os.path.join(os.path.dirname(__file__), "Employee_Salary_Analysis.ipynb")
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=1)
print(out_path)
