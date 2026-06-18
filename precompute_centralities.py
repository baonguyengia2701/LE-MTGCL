import torch
import networkx as nx
import time
import numpy as np
import os
import random

os.makedirs('./data/centrality_cache', exist_ok=True)

networks_info = [
    {'name': 'CPDB', 'file': './data/data_paper/CPDB_pan_cancer.pkl'},
    {'name': 'PathNet', 'file': './data/data_paper/PathNet_pan_cancer.pkl'},
    {'name': 'STRING', 'file': './data/data_paper/STRING_pan_cancer.pkl'}
]

def calculate_centrality(name, data_file):
    print("=" * 60)
    print(f"Processing network: {name} (from {data_file})")
    print("=" * 60)
    
    t_start = time.time()
    
    # Load data
    data = torch.load(data_file, map_location='cpu')
    num_nodes = data.x.shape[0]
    edges = data.edge_list.t().numpy()
    
    # Build Graph
    print(f"Building NetworkX graph with {num_nodes} nodes and {len(edges)} edges...")
    G = nx.Graph()
    G.add_nodes_from(range(num_nodes))
    G.add_edges_from(edges)
    
    # 1. Degree Centrality
    t0 = time.time()
    print("Calculating Degree Centrality...")
    deg_cent = nx.degree_centrality(G)
    deg_array = np.array([deg_cent[i] for i in range(num_nodes)], dtype=np.float32)
    print(f"Degree Centrality done in {time.time() - t0:.2f}s")
    
    # 2. PageRank
    t0 = time.time()
    print("Calculating PageRank...")
    pagerank = nx.pagerank(G, alpha=0.85)
    pr_array = np.array([pagerank[i] for i in range(num_nodes)], dtype=np.float32)
    print(f"PageRank done in {time.time() - t0:.2f}s")
    
    # 3. Betweenness Centrality (Approximate using k=200)
    t0 = time.time()
    print("Calculating Betweenness Centrality (k=200)...")
    betweenness = nx.betweenness_centrality(G, k=200, normalized=True)
    bet_array = np.array([betweenness[i] for i in range(num_nodes)], dtype=np.float32)
    print(f"Betweenness Centrality done in {time.time() - t0:.2f}s")
    
    # 4. Closeness Centrality (Approximate using 200 random source nodes)
    t0 = time.time()
    print("Calculating Closeness Centrality (approximated using 200 random nodes)...")
    random.seed(42)
    sampled_nodes = random.sample(list(G.nodes()), 200)
    
    distances_sum = np.zeros(num_nodes, dtype=np.float32)
    reachable_counts = np.zeros(num_nodes, dtype=np.float32)
    
    for s in sampled_nodes:
        lengths = nx.single_source_shortest_path_length(G, s)
        for target, length in lengths.items():
            distances_sum[target] += length
            reachable_counts[target] += 1
            
    close_array = np.zeros(num_nodes, dtype=np.float32)
    for i in range(num_nodes):
        if distances_sum[i] > 0 and reachable_counts[i] > 0:
            close_array[i] = (reachable_counts[i] - 1) / distances_sum[i]
            
    print(f"Closeness Centrality done in {time.time() - t0:.2f}s")
    
    # Stack features
    centrality_features = np.stack([deg_array, pr_array, bet_array, close_array], axis=1)
    centrality_tensor = torch.tensor(centrality_features, dtype=torch.float32)
    
    cache_file = f'./data/centrality_cache/{name}_centrality.pt'
    torch.save(centrality_tensor, cache_file)
    print(f"Saved precomputed centrality tensor of shape {centrality_tensor.shape} to {cache_file}")
    print(f"Finished processing {name} in {time.time() - t_start:.2f}s\n")

for net in networks_info:
    cache_file = f"./data/centrality_cache/{net['name']}_centrality.pt"
    if os.path.exists(cache_file):
        print(f"Centrality cache already exists for {net['name']} at {cache_file}. Skipping calculation.")
    else:
        calculate_centrality(net['name'], net['file'])

print("All precomputation checks/calculations completed successfully!")
