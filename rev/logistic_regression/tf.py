#!/usr/bin/env python
# coding: utf-8

# In[17]:


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import binary_crossentropy
from tensorflow.keras.metrics import Accuracy
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split


# In[8]:


data=pd.read_csv('data/Study.csv')
data.head()


# In[9]:


x=data.drop(columns=['Passed']).values
y=data['Passed'].values

print(f"x shape : {x.shape}")
print(f"y shape : {y.shape}")


# In[11]:


x_mean=np.mean(x,axis=0)
x_std=np.std(x,axis=0)

x_norm=(x-x_mean)/x_std
x_train,x_temp,y_train,y_temp=train_test_split(x_norm,y,train_size=0.7,random_state=1,shuffle=True)
x_val,x_test,y_val,y_test=train_test_split(x_temp,y_temp,test_size=0.5,random_state=1,shuffle=True)

print(f"x train : {x_train.shape}")
print(f"y train : {y_train.shape}")
print(f"x test : {x_test.shape}")
print(f"y test : {y_test.shape}")


# In[12]:


model = Sequential([
    tf.keras.Input(shape=(x.shape[1],)),
    Dense(units=1,activation='sigmoid')
])
model.summary()


# In[19]:


model.compile(
    optimizer=Adam(learning_rate=0.01),
    loss='binary_crossentropy',
    metrics=[Accuracy]
)


# In[22]:


early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=20,
    restore_best_weights=True
)


# In[23]:


model.fit(x_train,y_train,validation_data=(x_val,y_val),epochs=1000,callbacks=[early_stopping])


# In[24]:


norm_w,norm_b = model.layers[-1].get_weights()
norm_w=norm_w.flatten()
norm_b=float(norm_b[0])
print(f' w : {norm_w} , b :{norm_b}')


# In[ ]:


w = w.numpy().flatten() if hasattr(w, 'numpy') else w
b = b.numpy().item() if hasattr(b, 'numpy') else b

# Generate evenly spaced x1 values (StudyHours normalized)
x1_vals = np.linspace(x_norm[:, 0].min(), x_norm[:, 0].max(), 100)

# Compute x2 values for the decision boundary: w1*x1 + w2*x2 + b = 0 → x2 = -(w1*x1 + b)/w2
if abs(w[1]) > 1e-9:
    x2_vals = -(w[0] * x1_vals + b) / w[1]
else:
    print("Warning: vertical decision boundary")
    x2_vals = np.zeros_like(x1_vals)

# Plot
plt.figure(figsize=(6, 5))
plt.scatter(x_norm[y == 0, 0], x_norm[y == 0, 1], color='red', marker='x', label='Failed')
plt.scatter(x_norm[y == 1, 0], x_norm[y == 1, 1], color='blue', marker='o', label='Passed')

plt.plot(x1_vals, x2_vals, color='green', label='Decision Boundary')
plt.xlabel("StudyHours (normalized)")
plt.ylabel("SleepHours (normalized)")
plt.legend()
plt.title("TensorFlow Logistic Regression Decision Boundary")
plt.grid(True)
plt.show()


# In[ ]:




