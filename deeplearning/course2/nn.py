#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import tensorflow as tf
from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler,OneHotEncoder
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA


# In[2]:


iris=load_iris()
X=iris.data


scaler = StandardScaler()
X= scaler.fit_transform(iris.data).astype(np.float32)
encoder=OneHotEncoder(sparse_output=False)
Y=encoder.fit_transform(iris.target.reshape(-1,1))
X=X.T
Y=Y.T

print(f"X shape : {X.shape}")
print(f"Y shape : {Y.shape}")


# In[3]:


def define_layers(X,Y,hidden):
    n_x=X.shape[0]
    n_y=Y.shape[0]
    layers=[n_x]+hidden+[n_y]
    return layers
layers=define_layers(X,Y,[8,4,2])
print(layers)


# In[4]:


def initialize_params(layers):
    L=len(layers)
    params={}
    initializater=tf.initializers.GlorotUniform()
    for l in range(1,L):
        params[f"w{l}"]=tf.Variable(initial_value=initializater(shape=[layers[l],layers[l-1]]))
        params[f"b{l}"]=tf.Variable(tf.zeros([layers[l],1]))
    return params

params= initialize_params(layers)
print(params.keys())


# In[5]:


def forward_propagation(X,params):
    L=len(params)//2
    A=X
    for l in range(1,L):
        A_prev=A
        Z=tf.add(tf.matmul(params[f"w{l}"],A_prev),params[f"b{l}"])
        A=tf.keras.activations.relu(Z)
    zL=tf.add(tf.matmul(params[f"w{L}"],A),params[f"b{L}"])
    aL=tf.keras.activations.softmax(zL)
    return aL
aL=forward_propagation(X,params)
print(aL)


# In[23]:


def compute_cost(aL,Y):
    cost = tf.reduce_mean(tf.keras.losses.categorical_crossentropy(Y,aL))
    return cost
cost = compute_cost(aL,Y)
print(f"cost : {cost}")


# In[19]:


def create_mini_batches(X, Y, batch_size):
    m = X.shape[1]
    permutation = tf.random.shuffle(tf.range(m))
    X_shuffled = tf.gather(X, permutation, axis=1)
    Y_shuffled = tf.gather(Y, permutation, axis=1)

    mini_batches = []
    num_batches = m // batch_size

    for i in range(num_batches):
        X_batch = X_shuffled[:, i*batch_size:(i+1)*batch_size]
        Y_batch = Y_shuffled[:, i*batch_size:(i+1)*batch_size]
        mini_batches.append((X_batch, Y_batch))

    return mini_batches


# In[20]:


def train_model(X, Y, layers_hidden, epochs=100, learn_rate=0.0005, batch_size=8):
    layers = define_layers(X, Y, layers_hidden)
    params = initialize_params(layers)
    optimizer = tf.optimizers.Adam(learn_rate)
    costs = []

    for epoch in range(epochs):
        epoch_cost = 0
        mini_batches = create_mini_batches(X, Y, batch_size)

        for i, (X_batch, Y_batch) in enumerate(mini_batches):
            with tf.GradientTape() as tp:
                aL = forward_propagation(X_batch, params)
                cost = compute_cost(aL, Y_batch)
            grads = tp.gradient(cost, params.values())
            optimizer.apply_gradients(zip(grads, params.values()))

            batch_cost = cost.numpy()
            epoch_cost += batch_cost

            print(f"Epoch {epoch+1}/{epochs} | Batch {i+1}/{len(mini_batches)} - cost: {batch_cost:.4f}")

        avg_cost = epoch_cost / len(mini_batches)
        costs.append(avg_cost)
        print(f"➡️ Epoch {epoch+1} completed - Average Cost: {avg_cost:.4f}\n")

    return params, costs


# In[21]:


params,costs=train_model(X,Y,[32,16])
print(params)


# In[22]:


epochs=range(len(costs))
plt.figure(figsize=(8, 5))
plt.plot(epochs, costs, color='blue', linewidth=2)
plt.title('Cost per Epoch')
plt.xlabel('Epoch')
plt.ylabel('Cost')
plt.grid(True)
plt.show()


# In[ ]:




