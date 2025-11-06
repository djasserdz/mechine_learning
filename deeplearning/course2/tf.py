#!/usr/bin/env python
# coding: utf-8

# In[27]:


import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.layers import Dense,Dropout,BatchNormalization
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt


# In[21]:


(X_train,Y_train) , (X_test,Y_test) = mnist.load_data()

X_train = X_train.reshape(X_train.shape[0], -1).astype('float32') / 255.0
X_test = X_test.reshape(X_test.shape[0], -1).astype('float32') / 255.0

Y_train = to_categorical(Y_train, 10)
Y_test = to_categorical(Y_test, 10)

print(f"X shape : {X_train.shape}")
print(f"Y shape : {Y_train.shape}")

x_test,x_val,y_test,y_val=train_test_split(X_test, Y_test, test_size=0.5, random_state=42)


print(f"X val shape : {x_val.shape}")
print(f"Y val shape : {y_val.shape}")


# In[22]:


l2_lambda=0.001
regularizer = tf.keras.regularizers.L2(l2_lambda)


# In[ ]:


model = Sequential([
    tf.keras.Input(shape=(X_train.shape[1],)),
    Dense(units=256, kernel_regularizer=regularizer),
    BatchNormalization(),
    tf.keras.layers.Activation("relu"),
    Dropout(0.3),
    Dense(units=128, kernel_regularizer=regularizer),
    BatchNormalization(),
    tf.keras.layers.Activation("relu"),
    Dropout(0.2),
    Dense(units=64, kernel_regularizer=regularizer),
    BatchNormalization(),
    tf.keras.layers.Activation("relu"),
    Dropout(0.1),
    Dense(units=32, kernel_regularizer=regularizer),
    BatchNormalization(),
    tf.keras.layers.Activation("relu"),
    Dropout(0.1),
    Dense(units=Y_train.shape[1],activation="softmax")
])
model.summary()


# In[24]:


model.compile(
    optimizer='adam',
    loss='categorical_crossentropy',
    metrics=['accuracy']
)


# In[26]:


history=model.fit(X_train,Y_train,validation_data=(x_val,y_val),epochs=50,batch_size=64)


# In[32]:


plt.figure(figsize=(12, 4))

# Plot accuracy
plt.subplot(1, 2, 1)
plt.plot(history.history['accuracy'], label='Training Accuracy')
plt.plot(history.history['val_accuracy'], label='Validation Accuracy')
plt.title('Model Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)

# Plot loss
plt.subplot(1, 2, 2)
plt.plot(history.history['loss'], label='Training Loss')
plt.plot(history.history['val_loss'], label='Validation Loss')
plt.title('Model Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()


# In[35]:


def predict(model, X):
    """
    Make predictions using Keras model
    X shape: (samples, features) - standard Keras format
    """
    predictions = model.predict(X, verbose=0)
    predicted_classes = tf.argmax(predictions, axis=1)
    return predicted_classes

def evaluate_model(model, X, Y, num_samples_to_show=10):
    """
    Evaluate Keras model
    X shape: (samples, features)
    Y shape: (samples, classes) - one-hot encoded
    """
    # Get predictions
    preds = predict(model, X)
    labels = tf.argmax(Y, axis=1)

    # Compute accuracy
    acc = tf.reduce_mean(tf.cast(tf.equal(preds, labels), tf.float32))
    print(f"\n✅ Accuracy: {acc.numpy() * 100:.2f}%")

    # Show some example predictions
    print("\n🔍 Sample predictions (actual → predicted):")
    sample_indices = np.random.choice(X.shape[0], size=min(num_samples_to_show, X.shape[0]), replace=False)
    for i in sample_indices:
        print(f"Sample {i}: Actual = {labels[i].numpy()}, Predicted = {preds[i].numpy()}")

    return acc


# In[36]:


print("train accuracy")
evaluate_model(model,X_train,Y_train,20)
print("val accuracy")

evaluate_model(model,x_val,y_val,20)

print("test accuracy")

# Evaluate test data
evaluate_model(model,x_test,y_test,20)


# In[ ]:




