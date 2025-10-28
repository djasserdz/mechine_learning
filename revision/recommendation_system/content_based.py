#!/usr/bin/env python
# coding: utf-8

import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Dense
from tensorflow.keras.losses import MeanSquaredError
from tensorflow.keras import regularizers
from recsysNN_utils import *
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler

# Load data
item_train, user_train, y, item_features, user_features, item_vecs, movie_dict, user_to_genre = load_data()
print(f"Item train shape: {item_train.shape}")
print(f"User train shape: {user_train.shape}")
print(f"Y train shape: {y.shape}")
print(f"Items features shape: {item_features}")
print(f"User features: {user_features}")
print(f"Item vecs shape: {item_vecs.shape}")
print(f"Movie dict: {movie_dict}")
print(f"User genre: {user_to_genre}")

# Extract features (excluding ID columns)
x_movies = item_train[:, 1:]
x_movies_feature = item_features[1:]
x_users = user_train[:, 1:]
x_user_feature = user_features[1:]
print(f"\nX movie shape: {x_movies.shape}")
print(f"X user shape: {x_users.shape}")
print(f"Movie features: {x_movies_feature}")
print(f"User features: {x_user_feature}")

# Standardize features
scaler_movies = StandardScaler()
scaler_users = StandardScaler()
x_movies = scaler_movies.fit_transform(x_movies)
x_users = scaler_users.fit_transform(x_users)

# Train/Val/Test split: 70/15/15
x_movies_train, x_movies_temp, x_users_train, x_users_temp, y_train, y_temp, idx_train, idx_temp = train_test_split(
    x_movies, x_users, y, np.arange(len(y)), train_size=0.7, shuffle=True, random_state=1
)

x_movies_val, x_movies_test, x_users_val, x_users_test, y_val, y_test, idx_val, idx_test = train_test_split(
    x_movies_temp, x_users_temp, y_temp, idx_temp, train_size=0.5, shuffle=True, random_state=1
)

print(f"\nMovie/User training data shape: {x_movies_train.shape} / {x_users_train.shape}")
print(f"Movie/User validation data shape: {x_movies_val.shape} / {x_users_val.shape}")
print(f"Movie/User test data shape: {x_movies_test.shape} / {x_users_test.shape}")

# Model architecture
n_user_feature = x_users_train.shape[1]
n_movie_feature = x_movies_train.shape[1]
embedding_size = 64
l2_reg = regularizers.l2(1e-4)

user_nn = tf.keras.models.Sequential([
    tf.keras.layers.Dense(256, activation='relu', kernel_regularizer=l2_reg),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(128, activation='relu', kernel_regularizer=l2_reg),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dense(embedding_size, activation='linear')
])

item_nn = tf.keras.models.Sequential([
    tf.keras.layers.Dense(256, activation='relu', kernel_regularizer=l2_reg),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dropout(0.2),
    tf.keras.layers.Dense(128, activation='relu', kernel_regularizer=l2_reg),
    tf.keras.layers.BatchNormalization(),
    tf.keras.layers.Dense(embedding_size, activation='linear')
])

input_user = tf.keras.Input(shape=(n_user_feature,))
vu = user_nn(input_user)
vu = tf.keras.layers.Lambda(lambda x: tf.nn.l2_normalize(x, axis=1))(vu)

input_item = tf.keras.Input(shape=(n_movie_feature,))
vm = item_nn(input_item)
vm = tf.keras.layers.Lambda(lambda x: tf.nn.l2_normalize(x, axis=1))(vm)

output = tf.keras.layers.Dot(axes=1)([vu, vm])
model = tf.keras.Model([input_user, input_item], output)

model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
    loss=MeanSquaredError(),
    metrics=['mae']
)

model.summary()

# Callbacks
early_stop = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=20,
    restore_best_weights=True
)

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=10,
    min_lr=1e-6
)

# Training
history = model.fit(
    [x_users_train, x_movies_train], 
    y_train,
    validation_data=([x_users_val, x_movies_val], y_val),
    epochs=100,
    callbacks=[early_stop, reduce_lr],
    batch_size=64,
    verbose=1
)

# Evaluation
print("\n=== Model Evaluation ===")
train_loss, train_mae = model.evaluate([x_users_train, x_movies_train], y_train, verbose=0)
val_loss, val_mae = model.evaluate([x_users_val, x_movies_val], y_val, verbose=0)
test_loss, test_mae = model.evaluate([x_users_test, x_movies_test], y_test, verbose=0)

print(f"Train - Loss: {train_loss:.4f}, MAE: {train_mae:.4f}")
print(f"Val   - Loss: {val_loss:.4f}, MAE: {val_mae:.4f}")
print(f"Test  - Loss: {test_loss:.4f}, MAE: {test_mae:.4f}")

# Predictions on training set
print("\n=== Sample Predictions (Training Set) ===")
y_pred_train = model.predict([x_users_train, x_movies_train], batch_size=64, verbose=0)

for i in range(min(5, len(idx_train))):
    orig_idx = idx_train[i]
    user_id = int(user_train[orig_idx][0])
    movie_id = int(item_train[orig_idx][0])
    
    movie_info = movie_dict.get(movie_id, {'title': 'Unknown'})
    movie_title = movie_info.get('title', 'Unknown')
    
    print(f"User {user_id} rated '{movie_title}' → Actual: {y_train[i]:.1f}, Predicted: {y_pred_train[i][0]:.1f}")

# Predictions on test set
print("\n=== Sample Predictions (Test Set) ===")
y_pred_test = model.predict([x_users_test, x_movies_test], batch_size=64, verbose=0)

for i in range(min(5, len(idx_test))):
    orig_idx = idx_test[i]
    user_id = int(user_train[orig_idx][0])
    movie_id = int(item_train[orig_idx][0])
    
    movie_info = movie_dict.get(movie_id, {'title': 'Unknown'})
    movie_title = movie_info.get('title', 'Unknown')
    
    print(f"User {user_id} rated '{movie_title}' → Actual: {y_test[i]:.1f}, Predicted: {y_pred_test[i][0]:.1f}")

# Additional metrics
print("\n=== Detailed Test Metrics ===")
print(f"MSE: {mean_squared_error(y_test, y_pred_test):.4f}")
print(f"RMSE: {np.sqrt(mean_squared_error(y_test, y_pred_test)):.4f}")
print(f"MAE: {mean_absolute_error(y_test, y_pred_test):.4f}")
print(f"R² Score: {r2_score(y_test, y_pred_test):.4f}")

# Save model and scalers
model.save('collaborative_filtering_model.keras')
print("\nModel saved as 'collaborative_filtering_model.keras'")