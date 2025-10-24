#!/usr/bin/env python
# coding: utf-8

# In[10]:


import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split


# In[31]:


data=fetch_california_housing(as_frame=True)
x=np.array(data.data)
y=np.array(data.target)

print(f"x shape : {x.shape}")
print(f"y shape : {y.shape}")

x_mean,x_std=np.mean(x,axis=0),np.std(x,axis=0)

x_norm=(x-x_mean)/x_std


# In[28]:


x_train,x_temp,y_train,y_temp=train_test_split(x_norm,y,train_size=0.7,random_state=1,shuffle=True)
x_val,x_test,y_val,y_test=train_test_split(x_temp,y_temp,test_size=0.5,random_state=1,shuffle=True)

print(f"x train : {x_train.shape}")
print(f"y train : {y_train.shape}")

print(f"x test : {x_test.shape}")
print(f"y test : {y_test.shape}")


# In[34]:


def cost_function(x,y,w,b):
    m=x.shape[0]
    f=np.dot(x,w)+b
    cost = (1/(2*m))*np.sum((y-f)**2)
    return cost


# In[36]:


w = np.zeros(shape=(x.shape[1],))
b=0


cost = cost_function(x_train,y_train,w,b)
print(f"cost : {cost:.2f}")


# In[37]:


def compute_grads(x,y,w,b):
    m=x.shape[0]
    f=np.dot(x,w)+b
    dw=(1/m)*np.dot(x.T,(f-y))
    db=(1/m)*np.sum((f-y))
    return dw,db


# In[38]:


dw,db=compute_grads(x_train,y_train,w,b)
print(f"dw : {dw} , db : {db}")


# In[43]:


def gradient_decent(x,y,w,b,iteration=400,learning_rate=0.01):
    train_cost=[]
    for i in range(iteration):
        dw,db=compute_grads(x,y,w,b)
        w=w-learning_rate*dw
        b=b-learning_rate*db
        cost = cost_function(x,y,w,b)
        train_cost.append(cost)
    return w,b,train_cost


# In[40]:


final_w,final_b,train_cost=gradient_decent(x_train,y_train,w,b)
print(f"w : {final_w} , b : {final_b}")


# In[44]:


iters=range(len(train_cost))

plt.plot(iters,train_cost,color='red',label='Train cost')
plt.xlabel('iterations')
plt.ylabel('Train cost')
plt.legend()
plt.show()


# In[ ]:


y_pred = np.dot(x_test, w) + b


plt.figure(figsize=(10,5))
plt.plot(y[:100], label="Actual")
plt.plot(y_pred[:100], label="Predicted")
plt.title("Actual vs Predicted (First 100 Samples)")
plt.xlabel("Sample Index")
plt.ylabel("House Value")
plt.legend()
plt.show()


# In[ ]:




