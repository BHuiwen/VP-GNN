from attrdict import AttrDict
from torch_geometric.datasets import WebKB, WikipediaNetwork, Actor, Planetoid
from torch_geometric.utils import to_networkx, from_networkx, to_undirected
from torch_geometric.transforms import LargestConnectedComponents, ToUndirected
from experiments.node_classification import Experiment
import torch
import numpy as np
import pandas as pd
import time


from hyperparams import get_args_from_input

from preprocessing import rewiring, sdrf, fosr, digl, augVP

largest_cc = LargestConnectedComponents()


cornell = WebKB(root="data", name="Cornell")
wisconsin = WebKB(root="data", name="Wisconsin")
texas = WebKB(root="data", name="Texas")
squirrel = WikipediaNetwork(root="data", name="squirrel")
cora = Planetoid(root="data", name="cora")
citeseer = Planetoid(root="data", name="citeseer")
datasets = {"cornell": cornell, "wisconsin": wisconsin, "texas": texas, "squirrel": squirrel,  "cora": cora,"citeseer": citeseer}

for key in datasets:
    dataset = datasets[key]
    dataset.data.edge_index = to_undirected(dataset.data.edge_index)

def log_to_file(message, filename="results/node_classification.txt"):
    print(message)
    file = open(filename, "a")
    file.write(message)
    file.close()

default_args = AttrDict({
    "dropout": 0.5,
    "num_layers": 3,
    "hidden_dim": 128,
    "learning_rate": 1e-3,
    "layer_type": "R-GCN",
    "display": False,
    "num_trials": 100,
    "eval_every": 1,
    "rewiring": "none",
    "num_iterations": 50,
    "num_relations": 2,
    "patience": 100,
    "dataset": None
    })


results = []
# args = get_args_from_input_node()
args = default_args
args += get_args_from_input()

if args.dataset:
    # restricts to just the given dataset if this mode is chosen
    name = args.dataset
    datasets = {name: datasets[name]}

for key in datasets:
    accuracies = []
    print(f"TESTING: {key} ({args.rewiring})")
    dataset = datasets[key]
    if args.rewiring == "fosr":
        start_time = time.perf_counter()

        edge_index, edge_type, _ = fosr.edge_rewire(dataset.data.edge_index.numpy(), num_iterations=args.num_iterations)
        dataset.data.edge_index = torch.tensor(edge_index)
        dataset.data.edge_type = torch.tensor(edge_type)
        end_time = time.perf_counter()
        elapsed_time = end_time - start_time
        print(f"Elapsed time: {elapsed_time} seconds")
    elif args.rewiring == "sdrf":
        dataset.data.edge_index, dataset.data.edge_type = sdrf.sdrf(dataset.data, loops=args.num_iterations, remove_edges=False, is_undirected=True)
    elif args.rewiring == "digl":
        dataset.data.edge_index, dataset.data.edge_type = sdrf.sdrf(dataset.data, loops=args.num_iterations, remove_edges=False, is_undirected=True)
        dataset.data.edge_index = digl.rewire(dataset.data, alpha=0.1, eps=0.05)
        m = dataset.data.edge_index.shape[1]
        dataset.data.edge_type = torch.tensor(np.zeros(m, dtype=np.int64))
    elif args.rewiring =="VP":
        start_time = time.perf_counter()
        dataset= augVP.AugmentVirtualPath(dataset,num=args.num_path)
        end_time = time.perf_counter()
        elapsed_time = end_time - start_time
        print(f"Elapsed time: {elapsed_time} seconds")
    for trial in range(args.num_trials):
        print(f"TRIAL {trial+1}")
        train_acc, validation_acc, test_acc = Experiment(args=args, dataset=dataset).run()
        accuracies.append(test_acc)

    log_to_file(f"RESULTS FOR {key} ({args.rewiring}):\n")
    log_to_file(f"average acc: {np.mean(accuracies)}\n")
    log_to_file(f"plus/minus:  {2 * np.std(accuracies)/(args.num_trials ** 0.5)}\n\n")
    results.append({
        "dataset": key,
        "rewiring": args.rewiring,
        "num_iterations": args.num_iterations,
        "avg_accuracy": np.mean(accuracies),
        "ci":  2 * np.std(accuracies)/(args.num_trials ** 0.5),
        "num_path": args.num_path,
        "layer_type": args.layer_type
        })
    results_df = pd.DataFrame(results)
    with open('results/node_classification.csv', 'a') as f:
        results_df.to_csv(f, mode='a', header=f.tell()==0)
