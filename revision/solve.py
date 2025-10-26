from scipy.optimize import linprog

c=[-16000,-10000]

A=[
    [1,1],
    [2,1]
]
b=[400,600]

x_limit= (0,None)
y_limit=(0,None)

result = linprog(c, A_ub=A, b_ub=b, bounds=[x_limit, y_limit], method='highs')

print("Optimal values:")
print(f"x = {result.x[0]}")
print(f"y = {result.x[1]}")
print(f"Maximum Z = {(-result.fun)}")