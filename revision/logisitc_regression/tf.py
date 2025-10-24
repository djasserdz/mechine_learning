#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense,Dropout
from tensorflow.keras.callbacks import EarlyStopping
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score


# In[6]:


data=load_breast_cancer(as_frame=True)
x=data.data
y=data.target

print(f"x shape : {x.shape}")
print(f"y shape : {y.shape}")


# In[8]:


x_subset = x.iloc[:100]
y_subset = y[:100]

fig, axes = plt.subplots(6, 5, figsize=(20, 15))
axes = axes.flatten()

for i, feature in enumerate(x_subset.columns):
    axes[i].scatter(x_subset[feature], y_subset)
    axes[i].set_xlabel(feature)
    axes[i].set_ylabel('Target')
    axes[i].set_title(f'{feature} vs Target')

plt.tight_layout()
plt.show()


# In[9]:


x_norm=(x-np.mean(x,axis=0))/np.std(x,axis=0)

x_train,x_temp,y_train,y_temp=train_test_split(x_norm,y,train_size=0.7,random_state=1)
x_val,x_test,y_val,y_test=train_test_split(x_temp,y_temp,test_size=0.5,random_state=1)

print(f"x train shape : {x_train.shape}")
print(f"y train shape : {y_train.shape}")

print(f"x test shape : {x_test.shape}")
print(f"y test shape : {y_test.shape}")


# In[10]:


model=Sequential([
    tf.keras.Input(shape=(x.shape[1],)),
    Dense(units=128,activation='relu'),
    Dropout(0.3),
    Dense(units=64,activation='relu'),
    Dropout(0.2),
    Dense(units=32,activation='relu'),
    Dropout(0.1),
    Dense(units=1,activation='sigmoid')
])
model.summary()


# In[11]:


model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.01),
    loss=tf.keras.losses.BinaryCrossentropy(),
    metrics=['accuracy']
)


# In[12]:


early_stopping=EarlyStopping(monitor='val_loss',patience=20,restore_best_weights=True)


# In[13]:


history=model.fit(x_train,y_train,epochs=200,callbacks=[early_stopping],validation_data=(x_val,y_val),verbose=1)


# In[ ]:


y_train_pred=model.predict(x_train)
y_val_pred=model.predict(x_val)
y_test_pred=model.predict(x_test)

def evaluate(y_true, y_pred, label):
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    print(f"\n📊 {label} set metrics:")
    print(f"  Accuracy : {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall   : {recall:.4f}")
    print(f"  F1 Score : {f1:.4f}")


y_train_labels = (y_train_pred >= 0.5).astype(int)
y_val_labels   = (y_val_pred   >= 0.5).astype(int)
y_test_labels  = (y_test_pred  >= 0.5).astype(int)

evaluate(y_train, y_train_labels, "Train")
evaluate(y_val, y_val_labels, "Validation")
evaluate(y_test, y_test_labels, "Test")

