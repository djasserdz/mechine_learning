#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import tensorflow as tf

# List all available GPUs
gpus = tf.config.list_physical_devices('GPU')
print(gpus)


# In[ ]:


gpus = tf.config.list_physical_devices('GPU')
if gpus:
  # Restrict TensorFlow to only use the first GPU
  try:
    tf.config.set_visible_devices(gpus[0], 'GPU')
    logical_gpus = tf.config.list_logical_devices('GPU')
    print(len(gpus), "Physical GPUs,", len(logical_gpus), "Logical GPU")
  except RuntimeError as e:
    # Visible devices must be set before GPUs have been initialized
    print(e)



# In[ ]:


tf.debugging.set_log_device_placement(True)

# Place tensors on the CPU
with tf.device('/CPU:0'):
  a = tf.constant([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
  b = tf.constant([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

# Run on the GPU
c = tf.matmul(a, b)
print(c)


# In[1]:


import numpy as np
import tensorflow as tf
from tensorflow.keras.datasets import mnist
from tensorflow.keras.layers import Dense,Dropout,BatchNormalization
from tensorflow.keras.models import Sequential
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt


# In[2]:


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


# In[3]:


l2_lambda=0.0001
regularizer = tf.keras.regularizers.L2(l2_lambda)


# In[5]:


model = Sequential([
    tf.keras.Input(shape=(X_train.shape[1],)),
    Dense(units=512, kernel_regularizer=regularizer),
    BatchNormalization(),
    tf.keras.layers.Activation("relu"),
    Dropout(0.25),
    Dense(units=256, kernel_regularizer=regularizer),
    BatchNormalization(),
    tf.keras.layers.Activation("relu"),
    Dropout(0.2),
    Dense(units=128, kernel_regularizer=regularizer),
    BatchNormalization(),
    tf.keras.layers.Activation("relu"),
    Dropout(0.15),
    Dense(units=64, kernel_regularizer=regularizer),
    BatchNormalization(),
    tf.keras.layers.Activation("relu"),
    Dropout(0.1),
    Dense(units=Y_train.shape[1],activation="softmax")
])
model.summary()


# In[6]:


model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=0.001),
    loss='categorical_crossentropy',
    metrics=['accuracy']
)


# In[7]:


with tf.device('/GPU:0'):
 history=model.fit(X_train,Y_train,validation_data=(x_val,y_val),epochs=50,batch_size=64,verbose=1)


# In[8]:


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


# In[9]:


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


# In[10]:


print("train accuracy")
evaluate_model(model,X_train,Y_train,20)
print("val accuracy")

evaluate_model(model,x_val,y_val,20)

print("test accuracy")

# Evaluate test data
evaluate_model(model,x_test,y_test,20)

