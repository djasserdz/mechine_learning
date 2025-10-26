from scipy.optimize import linprog

# Coefficients (negative for maximization)
c = [-16000, -10000]

# Inequality constraints (Ax ≤ b)
A = [
    [1, 1],
    [2, 1]
]
b = [400, 600]

# Bounds for x and y (x ≥ 0, y ≥ 0)
x_bounds = (0, None)
y_bounds = (0, None)

# Solve
result = linprog(c, A_ub=A, b_ub=b, bounds=[x_bounds, y_bounds], method='highs')

# Display results
print("Optimal values:")
print(f"x = {result.x[0]:.2f}")
print(f"y = {result.x[1]:.2f}")
print(f"Maximum Z = {(-result.fun):.2f}")