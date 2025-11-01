#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import pandas as pd


# In[2]:


data=pd.read_csv('Study.csv')
data.head()


# In[8]:


X=data.drop(columns=["Passed"]).values
Y=data["Passed"].values

X=X.T
Y=Y.reshape(-1,1)
Y=Y.T

print(f"X shape : {X.shape}")
print(f"Y shape : {Y.shape}")


# In[15]:


def sigmoid(z):
    return 1/(1+np.exp(-z))


# In[9]:


def define_layers(X,Y,hidden_layers):
    n_x=X.shape[0]
    n_y=Y.shape[0]
    layers=[n_x]+hidden_layers+[n_y]
    return layers


# In[10]:


layers=define_layers(X,Y,[4,2])
print(f"layers : {layers}")


# In[13]:


def init_params(layers):
    params={}
    L=len(layers)
    for l in range(1,L):
        params[f"w{l}"]=np.random.randn(layers[l],layers[l-1])*0.01
        params[f"b{l}"]=np.zeros((layers[l],1))
    return params


# In[14]:


params=init_params(layers)
print(f"params : {params}")


# In[21]:


def forward_propagation(X,params):
    caches={}
    L=len(params)//2
    A=X
    for l in range(1,L):
        A_prev=A
        Z=np.dot(params[f"w{l}"],A_prev)+params[f"b{l}"]
        A=np.tanh(Z)
        caches[f"Z{l}"]=Z
        caches[f"A{L}"]=A
    zL = np.dot(params[f"w{L}"], A) + params[f"b{L}"]
    aL = sigmoid(zL)
    caches[f"Z{L}"] = zL
    caches[f"A{L}"] = aL

    return aL, caches


# In[22]:


AL,caches=forward_propagation(X,params)
print(f"AL : {AL}")
print(f" cache : {caches}")


# In[ ]:


def back_propagation(X, Y, params, caches):
    grads = {}
    L = len(params) // 2
    print(L)        # number of layers
    m = X.shape[1]

    # Ensure Y has same shape as final activation
    Y = Y.reshape(caches[f"A{L}"].shape)

    # --- Output layer ---
    A_L = caches[f"A{L}"]
    dZL = A_L - Y
    grads[f"dW{L}"] = (1/m) * np.dot(dZL, caches[f"A{L}"].T)
    grads[f"db{L}"] = (1/m) * np.sum(dZL, axis=1, keepdims=True)

    # --- Hidden layers ---
    for l in reversed(range(1, L)):
        dA = np.dot(params[f"W{l+1}"].T, dZL)
        Z = caches[f"Z{l}"]
        dZ = dA * (1 - np.power(np.tanh(Z), 2))  # derivative of tanh

        A_prev = X if l == 1 else caches[f"A{l-1}"]
        grads[f"dW{l}"] = (1/m) * np.dot(dZ, A_prev.T)
        grads[f"db{l}"] = (1/m) * np.sum(dZ, axis=1, keepdims=True)

        # Pass gradient to next iteration
        dZL = dZ

    return grads


# In[39]:


grads=back_propagation(X,Y,params,caches)
print(f"grads : {grads}")


# In[ ]:




