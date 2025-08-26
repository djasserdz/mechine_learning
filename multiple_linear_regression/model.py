#!/usr/bin/env python
# coding: utf-8

# In[36]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# In[37]:


data=pd.read_csv("Scores.csv")
data.head()


# In[38]:


X=np.array(data[['StudyHours','SleepHours','Projects']])
Y=np.array(data['Score']).reshape((-1,1))
w=np.zeros((X.shape[1],1))
b=0

print(f'X shape : {X.shape}')
print(f'Y shape : {Y.shape}')
print(f'W shape : {w.shape}')


# In[39]:


fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4))

ax1.scatter(X[:, 0], Y, c='blue', marker='x', label='StudyHours vs Score')
ax1.set_xlabel("StudyHours")
ax1.set_ylabel("Score")
ax1.legend()

ax2.scatter(X[:,1],Y,c='red',marker='x',label='SleepHours vs Score ')
ax2.set_xlabel("SleepHours")
ax2.set_ylabel("Score")
ax2.legend()

ax3.scatter(X[:,2],Y,c='red',marker='x',label='Projects vs Score ')
ax3.set_xlabel("Projects")
ax3.set_ylabel("Score")
ax3.legend()


plt.tight_layout()
plt.show()


# In[40]:


mean=np.mean(X,axis=0)
std=np.std(X,axis=0)

x_norm=(X-mean)/std


# In[41]:


def compute_cost(x,y,w,b):
    m=x.shape[0]
    f = np.dot(x,w) + b
    cost = (1/(2*m))*np.sum((f-y)**2)
    return cost

initial_cost=compute_cost(x_norm,Y,w,b)
print(f'cost : {initial_cost:.2f}')


# In[42]:


def compute_gradients(x,y,w,b):
    m=x.shape[0]
    f= np.dot(x,w) + b
    dw=(1/m)*np.dot(x.T,(f-y))
    db=(1/m)*np.sum((f-y))

    grads={"dw":dw,"db":db}

    return grads

grads=compute_gradients(x_norm,Y,w,b)
print(f'dw : {grads["dw"]} , db : {grads["db"]}')


# In[43]:


def gradient_decent(x,y,w,b,alpha=0.01,iteration=1000):
    for i in range(iteration):
        grads=compute_gradients(x,y,w,b)
        w=w-alpha*grads["dw"]
        b=b-alpha*grads["db"]

        cost = compute_cost(x,y,w,b)
        if i % 100 == 0 :
            print(f'cost at {i} iteration : {cost}')
    
    return w,b

final_w,final_b=gradient_decent(x_norm,Y,w,b)
print(f'w : {final_w} , b : {final_b}')


# In[ ]:


y_predection = np.dot(X,final_w) + final_b

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))

# StudyHours subplot
ax1.scatter(X[:, 0], Y, c='blue', marker='x', alpha=0.7, s=50, label='True Values')
ax1.scatter(X[:, 0], y_predection, c='red', marker='o', alpha=0.7, s=30, label='Predictions')
ax1.set_xlabel("StudyHours")
ax1.set_ylabel("Score")
ax1.set_title(f'StudyHours vs Score\n(Weight = {final_w[0]})')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Add trend line for predictions
study_sorted_idx = np.argsort(X[:, 0])
ax1.plot(X[study_sorted_idx, 0], y_predection[study_sorted_idx], 'r--', alpha=0.5, linewidth=2, label='Prediction Trend')

# SleepHours subplot
ax2.scatter(X[:, 1], Y, c='blue', marker='x', alpha=0.7, s=50, label='True Values')
ax2.scatter(X[:, 1], y_predection, c='red', marker='o', alpha=0.7, s=30, label='Predictions')
ax2.set_xlabel("SleepHours")
ax2.set_ylabel("Score")
ax2.set_title(f'SleepHours vs Score\n(Weight = {final_w[1]})')
ax2.legend()
ax2.grid(True, alpha=0.3)

# Add trend line for predictions
sleep_sorted_idx = np.argsort(X[:, 1])
ax2.plot(X[sleep_sorted_idx, 1], y_predection[sleep_sorted_idx], 'r--', alpha=0.5, linewidth=2, label='Prediction Trend')

# Projects subplot
ax3.scatter(X[:, 2], Y, c='blue', marker='x', alpha=0.7, s=50, label='True Values')
ax3.scatter(X[:, 2], y_predection, c='red', marker='o', alpha=0.7, s=30, label='Predictions')
ax3.set_xlabel("Projects")
ax3.set_ylabel("Score")
ax3.set_title(f'Projects vs Score\n(Weight = {final_w[2]})')
ax3.legend()
ax3.grid(True, alpha=0.3)

# Add trend line for predictions
project_sorted_idx = np.argsort(X[:, 2])
ax3.plot(X[project_sorted_idx, 2], y_predection[project_sorted_idx], 'r--', alpha=0.5, linewidth=2, label='Prediction Trend')

plt.tight_layout()
plt.show()



# In[ ]:




