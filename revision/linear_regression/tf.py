#!/usr/bin/env python
# coding: utf-8

# In[4]:


import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_california_housing
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split


# In[2]:


data=fetch_california_housing(as_frame=True)
x=data.data
y=data.target

print(f"x shape : {x.shape}")
print(f"y shape : {y.shape}")


# In[3]:


fig,axes=plt.subplots(4,2,figsize=(12,12))
axes=axes.flatten()
for i,feature in enumerate(x.columns):
    axes[i].scatter(x[feature][:100],y[:100],c='blue',marker='o',label='Data Points')
    axes[i].set_xlabel(feature)
    axes[i].set_ylabel('Target')
    axes[i].set_title(f"{feature} vs target")
plt.tight_layout()
plt.show()


# In[5]:


x_norm=(x-np.mean(x,axis=0))/np.std(x,axis=0)

x_train,x_temp,y_train,y_temp=train_test_split(x_norm,y,train_size=0.7,random_state=1)
x_val,x_test,y_val,y_test=train_test_split(x_temp,y_temp,test_size=0.5,random_state=1)

print(f"x train shape : {x_train.shape}")
print(f"y train shape : {y_train.shape}")

print(f"x test shape : {x_test.shape}")
print(f"y test shape : {y_test.shape}")


# In[6]:


model=Sequential([
    tf.keras.Input(shape=(x.shape[1],)),
    Dense(units=1,activation='linear')
])
model.summary()


# In[7]:


model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
    loss=tf.keras.losses.MeanSquaredError(),
    metrics=['r2']
)


# In[8]:


model.fit(x_train,y_train,validation_data=(x_val,y_val),callbacks=[EarlyStopping],epochs=100)


# In[ ]:




