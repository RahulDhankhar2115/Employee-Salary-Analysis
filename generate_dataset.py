import os
import random

import numpy as np
import pandas as pd


np.random.seed(42)
random.seed(42)

num_records = 1200
first_names_m = ["Rahul", "Amit", "Priya", "Ankit", "Rohan", "Saurav", "Vikas", "Manish", "Aditya", "Abhishek", "Deepak", "Nitin", "Rajesh", "Kunal", "Alok"]
first_names_f = ["Pooja", "Neha", "Ananya", "Sneha", "Shweta", "Kavita", "Riya", "Divya", "Swati", "Aarti", "Simran", "Megha", "Preeti", "Sonam", "Nisha"]
last_names = ["Kumar", "Sharma", "Singh", "Verma", "Jha", "Gupta", "Mishra", "Choudhary", "Sinha", "Prasad", "Yadav", "Pandey", "Das", "Roy", "Srivastava"]

departments = ["Engineering", "Data Science", "Human Resources", "Sales & Marketing", "Finance", "Product Management"]
education_levels = ["Bachelor's", "Master's", "PhD"]
locations = ["Patna", "Bangalore", "Hyderabad", "Pune", "Mumbai", "Delhi NCR"]
roles_by_dept = {
    "Engineering": ["Software Engineer", "Senior Developer", "DevOps Engineer", "Engineering Manager"],
    "Data Science": ["Data Analyst", "Data Scientist", "ML Engineer", "Lead Data Scientist"],
    "Human Resources": ["HR Associate", "HR Specialist", "HR Manager"],
    "Sales & Marketing": ["Sales Executive", "Marketing Analyst", "Sales Manager", "Marketing Director"],
    "Finance": ["Financial Analyst", "Accountant", "Finance Manager"],
    "Product Management": ["Associate Product Manager", "Product Manager", "Senior Product Manager"],
}

data = []
for i in range(1, num_records + 1):
    gender = random.choice(["Male", "Female"])
    first_name = random.choice(first_names_m if gender == "Male" else first_names_f)
    name = f"{first_name} {random.choice(last_names)}"
    department = random.choice(departments)
    role = random.choice(roles_by_dept[department])
    education = random.choice(education_levels)
    experience = min(25, max(0, int(np.random.normal(loc=6, scale=4))))
    age = 22 + experience + random.randint(0, 5)
    location = random.choice(locations)
    performance = random.choices([1, 2, 3, 4, 5], weights=[0.05, 0.15, 0.50, 0.20, 0.10])[0]

    role_weight = 2.4 if "Director" in role else (1.6 if "Senior" in role or "Lead" in role or "Manager" in role else 1.0)
    education_weight = 1.0 if education == "Bachelor's" else (1.25 if education == "Master's" else 1.5)
    location_weight = 1.3 if location in ["Bangalore", "Mumbai"] else (1.15 if location in ["Hyderabad", "Pune", "Delhi NCR"] else 1.0)

    salary = (400000 + experience * 85000) * role_weight * education_weight * location_weight
    salary = max(300000, round(salary + np.random.normal(0, 50000), -3))
    bonus_pct = {1: 0.0, 2: 0.03, 3: 0.08, 4: 0.14, 5: 0.22}[performance]
    bonus = round(salary * bonus_pct, -2)

    data.append({
        "Employee_ID": f"EMP{1000 + i}",
        "Name": name,
        "Gender": gender,
        "Age": age,
        "Department": department,
        "Job_Title": role,
        "Years_of_Experience": experience,
        "Education_Level": education,
        "Location": location,
        "Performance_Rating": performance,
        "Base_Salary_INR": salary,
        "Bonus_INR": bonus,
    })

df = pd.DataFrame(data)

for idx in np.random.choice(df.index, size=15, replace=False):
    df.loc[idx, "Base_Salary_INR"] = np.nan
for idx in np.random.choice(df.index, size=10, replace=False):
    df.loc[idx, "Education_Level"] = np.nan

for idx in np.random.choice(df.index, size=20, replace=False):
    location = df.loc[idx, "Location"]
    df.loc[idx, "Location"] = f"  {location.lower()} " if random.random() > 0.5 else location.upper()

duplicates = df.sample(n=8, random_state=42)
df = pd.concat([df, duplicates], ignore_index=True)

outlier_indices = np.random.choice(df.index, size=4, replace=False)
df.loc[outlier_indices[0], "Base_Salary_INR"] = 45000000
df.loc[outlier_indices[1], "Base_Salary_INR"] = 38000000
df.loc[outlier_indices[2], "Base_Salary_INR"] = -500000
df.loc[outlier_indices[3], "Base_Salary_INR"] = 15000

output_path = os.path.join(os.path.dirname(__file__), "employee_salary_data.csv")
df.to_csv(output_path, index=False)
print(f"Created {len(df)} rows in {output_path}")
