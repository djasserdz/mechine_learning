#!/usr/bin/env python
# coding: utf-8

# In[52]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# In[53]:


data=pd.read_csv('Study.csv')
data.head(5)


# In[ ]:


X=np.array(data[['StudyHours','SleepHours']])
Y=np.array(data['Passed'])
w=np.zeros(X.shape[1])
b=0

print(f'X shape : {X.shape}')
print(f'Y shape : {Y.shape}')
print(f'w : {w}')
print(f'w shape : {w.shape}')


# In[36]:


plt.scatter(X[Y==0,0],X[Y==0,1],c='red',marker='x',label='failed')
plt.scatter(X[Y==1,0],X[Y==1,1],c='blue',marker='o',label='passed')
plt.xlabel('StudyHours')
plt.ylabel('SleepHours')
plt.legend()
plt.show()


# In[55]:


def sigmoid(z):
    return 1/(1+np.exp(-z))

x_norm=(X-np.mean(X,axis=0))/np.std(X,axis=0)


# In[56]:


def cost_function(x,y,w,b):
    m=x.shape[0]
    f= np.dot(x,w) + b
    h=sigmoid(f)
    h = np.clip(h, 1e-9, 1 - 1e-9)
    cost = -(1/m) * np.sum(y*np.log(h) + (1-y)*np.log(1-h))
    return cost
cost = cost_function(x_norm,Y,w,b)
print(f'cost : {cost:.2f}')


# In[57]:


def compute_gradients(x,y,w,b):
    m=x.shape[0]
    f = np.dot(x, w) + b
    h = sigmoid(f)
    dw = (1/m) * np.dot(x.T, (h - y))   
    db = (1/m) * np.sum(h - y)
    return {"dw": dw, "db": db}

grads=compute_gradients(x_norm,Y,w,b)
print(f'dw : {grads["dw"]} , db : {grads["db"]}')


# In[58]:


def gradient_decent(x,y,w,b,alpha=0.001,iteration=10000):
    for i in range(iteration):
        grads=compute_gradients(x_norm,Y,w,b)
        w=w-alpha*grads["dw"]
        b=b-alpha*grads["db"]
        cost = cost_function(x,y,w,b)
        if i % 1000 ==0:
            print(f'cost at {i} iteration : {cost:.2f}')
    
    return w,b

final_w,final_b=gradient_decent(x_norm,Y,w,b)
print(f'w : {final_w} , b : {final_b}')


# In[61]:


plt.figure(figsize=(6, 5))

# Plot data points
plt.scatter(X[Y==0, 0], X[Y==0, 1], c='red', marker='x', label="Failed")
plt.scatter(X[Y==1, 0], X[Y==1, 1], c='blue', marker='o', label="Passed")

# Decision boundary
x1_vals = np.linspace(X[:, 0].min(), X[:, 0].max(), 100)
if abs(final_w[1]) > 1e-9:  # avoid division by zero
    x2_vals = -(final_b + final_w[0]*x1_vals) / final_w[1]
    plt.plot(x1_vals, x2_vals, c='green', label="Decision Boundary")
else:
    print("Warning: vertical decision boundary")

# Labels and title
plt.xlabel('Exam 1')
plt.ylabel('Exam 2')
plt.legend()
plt.title("Logistic Regression Decision Boundary")
plt.grid(True)
plt.show()


# In[ ]:




