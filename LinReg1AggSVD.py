import os
import numpy as np
import random

# Get MNIST digits dataset from sklearn
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error  

# Load MNIST dataset
mnist = fetch_openml('mnist_784', version=1)
X, y = mnist.data, mnist.target.astype(int)

# Use Dirichlet distribution to partition the dataset into non-IID subsets for 10 User Equipment (UEs)
def partition_dataset_dirichlet(dataset, num_users=10, alpha=0.5):
    num_classes = 10  # MNIST has 10 classes (digits 0-9)
    class_indices = {i: [] for i in range(num_classes)}

    # Group indices by class
    for idx, (_, label) in enumerate(dataset):
        class_indices[label].append(idx)

    user_data_indices = {i: [] for i in range(num_users)}

    # For each class, distribute its samples among users according to a Dirichlet distribution
    for c in range(num_classes):
        class_samples = class_indices[c]
        np.random.shuffle(class_samples)

        # Sample proportions for each user from a Dirichlet distribution
        proportions = np.random.dirichlet(alpha * np.ones(num_users))

        # Calculate the number of samples for each user based on the proportions
        num_samples_per_user = (proportions * len(class_samples)).astype(int)

        # Distribute the samples to users
        start_idx = 0
        for user in range(num_users):
            end_idx = start_idx + num_samples_per_user[user]
            user_data_indices[user].extend(class_samples[start_idx:end_idx])
            start_idx = end_idx

    return user_data_indices

# Partition the dataset for 10 users
user_data_indices = partition_dataset_dirichlet(list(zip(X, y)), num_users=10, alpha=0.5)

# Print the number of samples for each user
print("===== User Data Distribution =====")
for user, indices in user_data_indices.items():
    print(f"User {user}: {len(indices)} samples")

# Each UE performs linear regression on its local dataset and export model vectors
print("\n===== UE Model Performance =====")
ue_model_params = {}
for user, indices in user_data_indices.items():
    X_user = X.iloc[indices]
    y_user = y.iloc[indices]

    # Split the user's data into training and testing sets
    X_train, X_test, y_train, y_test = train_test_split(X_user, y_user, test_size=0.2, random_state=42)

    # Train a linear regression model on the user's local dataset
    model = LinearRegression()
    model.fit(X_train, y_train)

    # Predict on the test set and calculate mean squared error
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)

    slope = model.coef_         # model vector (slope)
    offset = model.intercept_   # model offset/intercept

    # SVD of UE weight vector (as matrix)
    W = slope.reshape(-1, 1)  # shape (n_features, 1)
    U, S, Vt = np.linalg.svd(W, full_matrices=False)
    k = len(S)

    # choose reduced ranks
    k2 = min(k - 1, k) if k > 1 else 1
    k1 = max(1, k2 - 1)

    if k > 1:
        fine_W = (U[:, :k2] * S[:k2]) @ Vt[:k2, :]
        coarse_W = (U[:, :k1] * S[:k1]) @ Vt[:k1, :]
    else:
        fine_W = W.copy()
        coarse_W = W.copy()

    fine_slope = fine_W.flatten()
    coarse_slope = coarse_W.flatten()

    ue_model_params[user] = {
        "slope": slope,
        "offset": offset,
        "mse": mse,
        "svd_k": k,
        "svd_k2": k2,
        "svd_k1": k1,
        "fine_slope": fine_slope,
        "coarse_slope": coarse_slope,
    }

    print(
        f"User {user}: MSE={mse:.4f}, k={k}, k2={k2}, k1={k1}, "
        f"slope_shape={slope.shape}, fine_slope_norm={np.linalg.norm(fine_slope):.4f}, "
        f"coarse_slope_norm={np.linalg.norm(coarse_slope):.4f}"
    )

# 2 edge nodes (base stations) aggregate the model vectors from their associated UEs
print("\n===== Edge Node Aggregation =====")
edge_node_1_users = [0, 1, 2, 3, 4]  # Edge Node 1 serves UEs 0-4
edge_node_2_users = [5, 6, 7, 8, 9]  # Edge Node 2 serves UEs 5-9
def aggregate_models(users):
    aggregated_slope = np.zeros_like(ue_model_params[users[0]]["slope"])
    aggregated_offset = 0.0
    total_samples = 0

    for user in users:
        num_samples = len(user_data_indices[user])
        total_samples += num_samples
        aggregated_slope += ue_model_params[user]["slope"] * num_samples
        aggregated_offset += ue_model_params[user]["offset"] * num_samples

    # Average the model parameters by the total number of samples
    aggregated_slope /= total_samples
    aggregated_offset /= total_samples

    return aggregated_slope, aggregated_offset, total_samples
# Aggregate models for Edge Node 1
edge_node_1_slope, edge_node_1_offset, edge_node_1_samples = aggregate_models(edge_node_1_users)
print(f"Edge Node 1: Aggregated slope shape = {edge_node_1_slope.shape}, Aggregated offset = {edge_node_1_offset:.4f}")
# Aggregate models for Edge Node 2
edge_node_2_slope, edge_node_2_offset, edge_node_2_samples = aggregate_models(edge_node_2_users)
print(f"Edge Node 2: Aggregated slope shape = {edge_node_2_slope.shape}, Aggregated offset = {edge_node_2_offset:.4f}")

# Cloud server aggregates the model vectors from the edge nodes to create a global model
print("\n===== Cloud Server Aggregation =====")
def aggregate_edge_node_models(edge_node_models):
    aggregated_slope = np.zeros_like(edge_node_models[0][0])
    aggregated_offset = 0.0
    total_samples = 0
    
    for slope, offset, num_samples in edge_node_models:
        total_samples += num_samples
        aggregated_slope += slope * num_samples
        aggregated_offset += offset * num_samples

    # Average the model parameters by the total number of samples
    aggregated_slope /= total_samples
    aggregated_offset /= total_samples

    return aggregated_slope, aggregated_offset
# Aggregate models from edge nodes
edge_node_models = [(edge_node_1_slope, edge_node_1_offset, edge_node_1_samples), (edge_node_2_slope, edge_node_2_offset, edge_node_2_samples)]
global_slope, global_offset = aggregate_edge_node_models(edge_node_models)
print(f"Cloud Server: Global slope shape = {global_slope.shape}, Global offset = {global_offset:.4f}")

# Evaluate the global model on a separate test set (using the entire MNIST test set for simplicity)
X_test, y_test = X, y  # already loaded as `mnist.data`, `mnist.target.astype(int)`
y_pred_global = X_test.dot(global_slope) + global_offset
global_mse = mean_squared_error(y_test, y_pred_global)
print(f"Global Model Mean Squared Error on Test Set = {global_mse:.4f}")
