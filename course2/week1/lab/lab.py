#!/usr/bin/env python
# coding: utf-8

# In[3]:


import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import matplotlib.pyplot as plt
import pandas as pd


# In[4]:


data=pd.read_csv('House.csv')
data.head(5)


# In[5]:


x=data['area'].values
y=data['price'].values

print(f'x shape : {x.shape}')
print(f'y shape : {y.shape}')


# In[7]:


plt.scatter(x,y,c='blue',marker='o',label='Data points')
plt.xlabel('Area')
plt.ylabel('Price')
plt.legend()
plt.show()


# In[16]:


model =Sequential([
    tf.keras.Input(shape=(1,)),
    Dense(units=1,activation='linear')
])
model.summary()


# In[17]:


w,b=model.get_weights()
print(f'w :{w.shape} , b : {b.shape}')


# In[18]:


model.compile(
    loss=tf.keras.losses.MeanSquaredError(),
    optimizer=tf.keras.optimizers.Adam(0.01)
)


# In[19]:


model.fit(x,y,epochs=20)


# In[ ]:


w,b=model.get_weights()
print(f'w : {w}, b :{b}')


# In[ ]:




