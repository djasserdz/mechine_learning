#!/usr/bin/env python
# coding: utf-8

# In[2]:


import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
import matplotlib.pyplot as plt
import pandas as pd


# In[3]:


data=pd.read_csv('SalaryData.csv')
data.head(5)


# In[4]:


x=data['YearsExperience'].values
y=data['Salary'].values

print(f'x shape : {x.shape}')
print(f'y shape : {y.shape}')


# In[5]:


plt.scatter(x,y,c='blue',label='Data points')
plt.xlabel('Years')
plt.ylabel('Salary')
plt.legend()
plt.show()


# In[18]:


norm_x=(x-np.mean(x))/np.std(x)
norm_y=(y-np.mean(y))/np.std(y)


model=Sequential([
    tf.keras.Input(shape=(1,)),
    Dense(units=1,activation='linear')
])

model.summary()


# In[ ]:


model.compile(
    loss='mse',
    optimizer=tf.keras.optimizers.Adam(0.01)
)


# In[26]:


model.fit(norm_x,norm_y,epochs=1000)


# In[27]:


w,b=model.get_weights()
print(f'w : {w},b : {b}')


# In[23]:


y_mean, y_std = y.mean(), y.std()
y_pred_norm = model.predict(norm_x)
y_pred = y_pred_norm * y_std + y_mean

# Plot
plt.scatter(x, y, label='Actual')
plt.plot(x, y_pred, color='red', label='Predicted')
plt.xlabel('Years')
plt.ylabel('Salary')
plt.legend()
plt.show()


# In[ ]:




