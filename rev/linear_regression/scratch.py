import numpy as np
import pandas as pd

# Set random seed for reproducibility
np.random.seed(42)

# Generate 200 data points
n_samples = 200

# Years of experience between 0 and 15
years_experience = np.random.uniform(0, 15, n_samples).round(2)

# True relationship: salary ≈ 35000 + 8500 * years_experience + noise
salary = 35000 + 8500 * years_experience + np.random.normal(0, 8000, n_samples)

# Create a DataFrame
data = pd.DataFrame({
    "YearsExperience": years_experience,
    "Salary": salary.round(2)
})

# Save to CSV
data.to_csv("data/SalaryData_large.csv", index=False)

print(data.head())
print(f"Generated {len(data)} samples and saved to data/SalaryData_large.csv ✅")
