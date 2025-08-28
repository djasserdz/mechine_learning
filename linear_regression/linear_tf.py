#!/usr/bin/env python
# coding: utf-8

# In[39]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense


# In[40]:


data=pd.read_csv('SalaryData.csv')
data.head(5)


# In[41]:


x=data['YearsExperience'].values
y=data['Salary'].values

print(f'x shape : {x.shape}')
print(f'y shape : {y.shape}')


# In[42]:


plt.scatter(x,y,marker="o",c='blue',label="Data points")
plt.xlabel('Years')
plt.xticks(np.arange(0,13,1))
plt.ylabel('Salary')
plt.yticks(np.arange(0,150000,15000))
plt.legend()
plt.show()


# In[49]:


model = Sequential([
    tf.keras.Input(shape=(1,)),
    Dense(units=1,input_dim=1,activation='linear')
])

model.summary()
layer=model.layers


# In[50]:


for layer in model.layers:
    weights = layer.get_weights()
    if weights:  
        W, b = weights
        print(f"Layer {layer.name}:")
        print("  W shape:", W.shape)
        print("  b shape:", b.shape)


# In[ ]:


x_shaped = x.reshape(-1, 1).astype('float32')
y_shaped = y.reshape(-1, 1).astype('float32')

# 2. Normalize inputs for better training
x_mean, x_std = x_shaped.mean(), x_shaped.std()
y_mean, y_std = y_shaped.mean(), y_shaped.std()

x_norm = (x_shaped - x_mean) / x_std
y_norm = (y_shaped - y_mean) / y_std

# 3. Model
model = Sequential([
    Dense(1, activation='linear', input_shape=(1,))
])
model.compile(optimizer=tf.keras.optimizers.Adam(0.05), loss='mse')

# 4. Train
model.fit(x_norm, y_norm, epochs=500, verbose=0)

# 5. Get weights in normalized space
W, b = model.layers[0].get_weights()

# 6. Convert back to original scale
W_real = (y_std / x_std) * W[0, 0]
b_real = y_std * b[0] + y_mean - W_real * x_mean

print("Real slope (W):", W_real)
print("Real intercept (b):", b_real)

# 7. Prediction
x_test = np.array([[5.5]])
x_test_norm = (x_test - x_mean) / x_std
y_pred_norm = model.predict(x_test_norm)
y_pred = y_pred_norm * y_std + y_mean
print(f"Prediction for 5.5 years: {y_pred[0,0]:.2f}")

# In[56]:


# Predictions for the line
y_pred = model.predict(x)

# Plot data points
plt.scatter(x, y, color='blue', label='Data')

# Plot regression line
plt.plot(x, y_pred, color='red', label='Prediction')

plt.legend()
plt.show()


# In[ ]:




