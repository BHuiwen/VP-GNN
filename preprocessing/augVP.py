import numpy as np
import torch_geometric
import torch
import networkx as nx
import torch_geometric.utils as utils
import math

def permutations(n, r):
    return math.factorial(n) // math.factorial(n - r)




def AugmentVirtualPath(dataset, num=5):
    for k in range(len(dataset)):
        data = dataset[k]
        resistance_matrix = compute_effective_matrix(data)
        n = data.num_nodes
        num_samples = num
        temperature = 0.1
        power = 30
        sampled_pairs = sample_node_pairs(resistance_matrix, num_samples, temperature, power)
        graph = utils.to_networkx(data)

        shortest_paths = {}

        for i, j in sampled_pairs:
            if nx.has_path(graph, i, j):
                shortest_path = nx.shortest_path(graph, source=i, target=j)
            else:
                shortest_path = [i,j]
            shortest_paths[(i, j)] = shortest_path

        shortest_path_lengths = torch.tensor([len(path) - 1 for path in shortest_paths.values()], dtype=torch.float)

        path_list = []

        for (i,j), path in shortest_paths.items():
            path_list.append(path)
        if dataset.name in ['cora', 'citeseer', 'texas','cornell','wisconsin','chameleon']:
            data.shortest_path_lengths = shortest_path_lengths
            data.shortest_paths = path_list
            dataset.data = data
        else:
            dataset[k].shortest_path_lengths = shortest_path_lengths
            dataset[k].shortest_paths = path_list

    return dataset




def compute_effective_matrix(data: torch_geometric.data.Data):
    graph = torch_geometric.utils.convert.to_networkx(data).to_undirected()
    laplacian = torch.tensor(nx.laplacian_matrix(graph).todense().astype("float"))
    pinv = torch.linalg.pinv(laplacian, hermitian=True)
    pinv_diagonal = torch.diagonal(pinv)
    resistance_matrix = pinv_diagonal.unsqueeze(0) + pinv_diagonal.unsqueeze(1) - 2 * pinv
    return resistance_matrix


def sample_node_pairs(resistance_matrix, num_samples, temperature=1.0, power=1.0):
    matrix_values = resistance_matrix.detach().cpu().numpy()

    n = matrix_values.shape[0]

    sampled_pairs = set()

    rows, cols = np.triu_indices(n, k=1)  

    probabilities = matrix_values[rows, cols]

    probabilities = np.power(probabilities, power)  
    probabilities /= probabilities.sum()  

    probabilities = np.exp(np.log(probabilities + 1e-8) / temperature)
    probabilities /= probabilities.sum() 

    if n < num_samples:
        sampled_indices = np.random.choice(len(rows), size=1, replace=False, p=probabilities)
    else:
        sampled_indices = np.random.choice(len(rows), size=num_samples, replace=False, p=probabilities)

    for idx in sampled_indices:
        node_pair = (rows[idx], cols[idx])
        sampled_pairs.add(node_pair)

    return list(sampled_pairs)