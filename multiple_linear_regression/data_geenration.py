import numpy as np
import pandas as pd

# Set seed for reproducibility
np.random.seed(42)

# Number of samples
m = 100  

# Features
StudyHours = np.random.uniform(1, 10, m)      # hours studied
SleepHours = np.random.uniform(5, 9, m)       # hours slept
Projects = np.random.randint(0, 5, m)         # number of projects

# Combine into X
X = np.column_stack((StudyHours, SleepHours, Projects))

# True weights and bias (unknown in real life)
true_w = np.array([5, 2, 10])   # one weight per feature
true_b = 20                     # bias

# Generate target with some noise
y = X @ true_w + true_b + np.random.randn(m) * 3  # shape (100,)

# Convert to DataFrame for inspection
data = pd.DataFrame({
    "StudyHours": StudyHours,
    "SleepHours": SleepHours,
    "Projects": Projects,
    "Score": y
})

print(data.head())
data.to_csv("student_scores.csv", index=False)
