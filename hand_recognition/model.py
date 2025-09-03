#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from sklearn.model_selection import train_test_split


# In[3]:


x=np.load('data/X.npy')
y=np.load('data/y.npy')
print(x.shape)
print(y.shape)
x_normalized = x / 255.0 if x.max() > 1 else x


# In[ ]:


x_train,x_test,y_train,y_test = train_test_split(x_normalized,y,test_size=0.2,random_state=42,stratify=y)

print(f"Training samples: {x_train.shape[0]}")
print(f"Test samples: {x_test.shape[0]}")

print(f"Y shape: {y_train.shape}")
print(f"Y dtype: {y.dtype}")
print(f"Y unique values: {np.unique(y)}")
y_train=y_train.flatten()
print(f"Y shape: {y_train.shape}")



# In[ ]:


model = Sequential([
    tf.keras.Input(shape=(400,)),
    Dense(units=256,activation='relu',name='hidden_layer'),
    BatchNormalization(),
    Dropout(0.3),
    Dense(units=128,activation='relu',name='hidden_layer_1'),
    BatchNormalization(),
    Dropout(0.2),
    Dense(units=64,activation='relu',name='hidden_layer_2'),
    BatchNormalization(),
    Dropout(0.1),
    Dense(units=10,activation='softmax',name='output_layer')
])

model.summary()


# In[ ]:


model.compile(
    loss=tf.keras.losses.SparseCategoricalCrossentropy(),
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    metrics=["accuracy", tf.keras.metrics.AUC(name="auc")]
)


# In[ ]:


callbacks = [
    EarlyStopping(
        monitor='val_loss',
        patience=15,
        restore_best_weights=True,
        verbose=1
    ),
    ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=8,
        min_lr=1e-6,
        verbose=1
    )
]


# In[ ]:


model.fit(x_train,y_train,
          validation_split=0.2,
          epochs=100,batch_size=32,
          callbacks=callbacks,verbose=1)


# In[ ]:


test_loss, test_accuracy, test_auc = model.evaluate(x_test, y_test, verbose=0)
print(f"\nTest Results:")
print(f"Test Loss: {test_loss:.4f}")
print(f"Test Accuracy: {test_accuracy:.4f}")
print(f"Test AUC: {test_auc:.4f}")


# In[ ]:


predictions = model.predict(x_test[:10])
print(f"\nSample predictions:")
for i in range(10):
    prob = predictions[i][0]
    predicted_class = 1 if prob > 0.5 else 0
    actual_class = int(y_test.iloc[i] if hasattr(y_test, 'iloc') else y_test[i])
    print(f"Sample {i+1}: Predicted={predicted_class} (prob={prob:.3f}), Actual={actual_class}")


# In[ ]:




