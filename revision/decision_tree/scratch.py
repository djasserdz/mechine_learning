#!/usr/bin/env python
# coding: utf-8

# In[1]:


import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


# In[2]:


data=load_breast_cancer(as_frame=True)

x=data.data
y=data.target

print(f"x shape : {x.shape}")
print(f"y shape : {y.shape}")


# In[3]:


fig,axes=plt.subplots(6,5,figsize=(20,15))
axes=axes.flatten()
for i,feature in enumerate(x.columns):
    axes[i].scatter(x[feature][:50],y[:50])
    axes[i].set_xlabel(feature)
    axes[i].set_ylabel('Target')
    axes[i].set_title(f"{feature} vs target")
plt.tight_layout()
plt.show()


# In[13]:


def entropy(y):
    entropy=0
    if len(y) != 0:
        p=np.sum(y)/len(y)
        if p == 1 or p == 0:
            entropy=0
        else:
            entropy+=-p*np.log2(p)-(1-p)*np.log2(1-p)
    return entropy


# In[19]:


def split_data(X, node_indices, feature_index):
    threshold = np.mean(X[node_indices, feature_index])
    left = [i for i in node_indices if X[i, feature_index] <= threshold]
    right = [i for i in node_indices if X[i, feature_index] > threshold]
    return left, right


# In[ ]:


#def split_data(x,root_indecies,feature_index):
#    right=[]
#    left=[]
#    for i in root_indecies:
#        if x[i,feature_index]==1:
#            left.append(i)
#        else:
#            right.append(i)
#    return left,right


# In[20]:


def information_gain(x,y,node_indecise,feature):
    left,right=split_data(x,node_indecise,feature)
    x_node,y_node=x[node_indecise],y[node_indecise]
    x_left,y_left=x[left],y[left]
    x_right,y_right=x[right],y[right]
    info_gain=0
    h_node=entropy(y_node)
    h_left=entropy(y_left)
    h_right=entropy(y_right)
    w_left=(len(y_left))/len(y_node)
    w_right=(len(y_right))/len(y_node)

    info_gain+=h_node-(h_left*w_left+h_right*w_right)
    return info_gain


# In[29]:


def get_best_split(x,y,node_indices):
    num_features=x.shape[1]
    best_feature_idx = -1
    max_info_gain=0
    for i in range(num_features):
        info_gain=information_gain(x,y,node_indices,feature=i)
        if info_gain > max_info_gain:
            best_feature_idx=i
            max_info_gain=info_gain
    return best_feature_idx


# In[30]:


X=x.values
Y=y.values

node_indices = np.arange(len(X))

info_gain_results = []

for i, feature_name in enumerate(x.columns):
    gain = information_gain(X,Y,node_indices,i)
    info_gain_results.append((i, feature_name, gain))

info_gain_results.sort(key=lambda x: x[2], reverse=True)

print(f"{'Feature Index':<15} {'Feature Name':<30} {'Information Gain'}")
print("-" * 70)
for idx, name, gain in info_gain_results:
    print(f"{idx:<15} {name:<30} {gain:.6f}")


# In[31]:


tree = []

def build_tree(X, y, node_indices, branch_name, max_depth, current_depth):
    # Base cases
    if len(node_indices) == 0:
        return
    if entropy(y[node_indices]) == 0:
        print(f"{branch_name} depth {current_depth} : pure node, stopping.")
        return
    if current_depth == max_depth:
        print(f"{branch_name} depth {current_depth} : reached max depth.")
        return

    best_feature_idx= get_best_split(X, y, node_indices)
    if best_feature_idx == -1:
        print(f"{branch_name} depth {current_depth} : no further gain.")
        return

    print(f"{branch_name} depth {current_depth} : split on feature {best_feature_idx}")

    left_indices, right_indices = split_data(X, node_indices, best_feature_idx)

    tree.append({
        "depth": current_depth,
        "feature": best_feature_idx,
        "left": left_indices,
        "right": right_indices
    })

    build_tree(X, y, left_indices, "left", max_depth, current_depth + 1)
    build_tree(X, y, right_indices, "right", max_depth, current_depth + 1)


# In[32]:


build_tree(X,Y,node_indices,"ROOT",max_depth=8,current_depth=0)


# In[ ]:


import networkx as nx
import matplotlib.pyplot as plt

def plot_tree(tree):
    G = nx.DiGraph()

    # Create nodes and edges
    for i, node in enumerate(tree):
        label = f"Depth {node['depth']}\nFeature {node['feature']}"
        G.add_node(i, label=label)
        # link to children if exist
        if len(node["left"]) > 0:
            G.add_edge(i, f"L-{i}")
            G.add_node(f"L-{i}", label=f"Left ({len(node['left'])})")
        if len(node["right"]) > 0:
            G.add_edge(i, f"R-{i}")
            G.add_node(f"R-{i}", label=f"Right ({len(node['right'])})")

    pos = nx.spring_layout(G, seed=42)
    labels = nx.get_node_attributes(G, "label")

    plt.figure(figsize=(12, 8))
    nx.draw(G, pos, with_labels=True, labels=labels, node_size=2000,
            node_color="lightblue", font_size=8, font_weight="bold",
            edgecolors="black")
    plt.title("Simplified Decision Tree Structure")
    plt.show()

