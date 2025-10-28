#!/usr/bin/env python
# coding: utf-8

# In[2]:


import numpy as np
import tensorflow as tf
from recsys_utils import *


# In[3]:


X,W,b,num_movies,num_features,num_users=load_precalc_params_small()
print(f"x shape : {X.shape}")
print(f"w shape : {W.shape}")
print(f"b shape : {b.shape}")
print(f"n movies : {num_movies}")
print(f"num features : {num_features}")
print(f"num users : {num_users}")


# In[4]:


Y,R=load_ratings_small()
print(f"y shape : {Y.shape}")
print(f"R shape : {R.shape}")
print(f"first 5 elements : {Y[:5]}")
print(f"first 5 elements : {R[:5]}")


# In[5]:


tsmean=np.mean(Y[0,R[0,:].astype(bool)])
print(f" average rating of movie one : {tsmean}")


# In[6]:


def cost_function(W,X,B,Y,R,lambda_):
    n_users=R.shape[1]
    num_movies=R.shape[0]
    J=0
    for j in range(n_users):
        for i in range(num_movies):
            J+=np.square(R[i,j]*np.dot(W[j,:],X[i,:])+B[0,j]-Y[i,j])
    J=J/2
    J=J+((lambda_/2)*(np.sum(np.square(W))+np.sum(np.square(X))))
    return J


# In[7]:


def cost_function_tf(W, X, B, Y, R, lambda_):
    # TensorFlow-based cost
    pred = tf.matmul(X, W, transpose_b=True) + B  # shape (num_movies, num_users)
    err = tf.multiply(R, pred - Y)
    cost = 0.5 * tf.reduce_sum(tf.square(err))
    reg = (lambda_ / 2) * (tf.reduce_sum(tf.square(W)) + tf.reduce_sum(tf.square(X)))
    return cost + reg


# In[8]:


num_movies_r=5
num_users_r=5
num_features_r=5
X_r=X[:num_movies_r,:num_features_r]
W_r=W[:num_users_r,:num_features_r]
b_r = b[0, :num_users_r].reshape(1,-1)
Y_r=Y[:num_movies,:num_users_r]
R_r = R[:num_movies_r, :num_users_r]

cost=cost_function(W_r,X_r,b_r,Y_r,R_r,0)
print(f"cost : {cost:.2f}")


# In[9]:


J=cost_function(X_r,W_r,b_r,Y_r,R_r,1.5)
print(f"Cost (with regularization): {J:0.2f}")


# In[10]:


movie_list,movie_list_df=load_Movie_List_pd()


# In[11]:


Y,R=load_ratings_small()
Ynorm,Ymean=normalizeRatings(Y,R)


# In[12]:


num_movies,num_users=Y.shape
num_features=100
tf.random.set_seed(1234)
W=tf.Variable(tf.random.normal((num_users,num_features),dtype=tf.float64,name="W"))
X=tf.Variable(tf.random.normal((num_movies,num_features),dtype=tf.float64,name="X"))
b=tf.Variable(tf.random.normal((1,num_users),dtype=tf.float64,name="b"))

optimizer=tf.keras.optimizers.Adam(learning_rate=1e-1)


# In[ ]:


iteration = 200
lambda_=1
for iters in range(iteration):
    with tf.GradientTape() as tp:
        cost_values=cost_function(W,X,b,Ynorm,R,lambda_)
    grads=tp.gradient(cost_function,[X,W,b])
    optimizer.apply_gradients(zip(grads,[X,W,b]))
    if iters % 20 == 0 :
        print(f"training cost {iters} : {cost_values:.2f}")


# In[ ]:




