import os

import numpy as np
import pandas as pd
import random

import torch
from torch.utils.data import DataLoader

import math
from torch import Tensor
import torch_geometric.transforms as T
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.graph import GraphStorage
from utils.sampler import TemporalNeighborSampler
from utils.data_processing import EdgeDataset, ObservedTrajectoryIndex, ObservedTrajectoryMix
from model.time_encoder import TimeEncoder, build_time_encoder 
from utils.data_processing import get_data, Graph, TemporalWalkSupervisionDataset, TemporalWalkLinkDataset
from utils.data_processing import collate_temporal_walk, collate_temporal_walk_link, TemporalWalkSupervisionDataDriven
from sklearn.metrics import roc_auc_score, average_precision_score
from utils.plots import *
from utils.util import gradient_direction_stats
from model.atlas import TemporalWalkEncoder
from utils.md5 import ensure_directory, generate_md5_id
from training.trainer import evaluate_link_prediction, train_walk_policy

if torch.cuda.is_available():
    dev = 'cuda'
else:
    dev = 'cpu'
    print("Device cuda not available, using cpu")    

device = torch.device(dev)

def set_seed(seed=2020):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


PATH_DATASET = './data/'

datasets = ['wikipedia', 'enron', 'taobao', 'collegemsg', 'mooc', 'reddit']

datasets = ['enron', 'collegemsg', 'mooc', 'reddit']
datasets = ['wikipedia', 'enron']
datasets = ['taobao']
datasets = ['wikipedia', 'enron', 'collegemsg', 'mooc', 'reddit']

random.seed(2020)

batch_size = 64
num_neighbors = 30
embedding_dim = 32 #16 # 32 
time_dim = 16 #8  # 16
hidden_dim = 128 #64 # 128
dropout = 0.1 # 0.2  # 0.1

track_gradients = True

split_masks = "isolated"
#split_masks = "expanded" 

#lambda_walks = [0.5, 0.3, 0.7, 0.1, 0.2, 1.0] # auxiliary task
#lambda_links = [0.5, 0.7, 0.3, 1.0, 1.0, 1.0] # main task

lambda_walks = [0.5, 0.3, 0.7] # auxiliary task
lambda_links = [0.5, 0.7, 0.3] # main task

lambda_walks = [0.2] # auxiliary task
lambda_links = [1] # main task

lam_bda = 0.5 # 0.5 is a reasonable default for balancing temporal and structural information

#modes = ["observed_hard", "observed_sampled", "observed_soft"]
#modes = ["observed_soft"]
modes = ["earliest", "sampled", "soft"]
modes = ["soft"]

learning_rate = 3e-4
time_learning_rate = 1e-4
weight_decay = 1e-4

experiment_root = "results/experiments/drivendata"
experiment_root = ensure_directory(experiment_root)

optimizer = None
time_encoder_type = "atlas"
testing_mode = False # get 10k observations

beta = -1 #0.001 # -1 quer dezir que vai escolher da media de betas, 0.001

# Beta alto da maior enfase a edges recentes 1
beta = 1 #0.1

if testing_mode:
    n_runs = 1
    epochs = 5
    datasets = ['wikipedia']
else:
    n_runs = 5
    epochs = 8
    #datasets = ['wikipedia', 'enron', 'taobao', 'collegemsg', 'mooc', 'reddit']
    #datasets = ['collegemsg', 'enron', 'mooc', 'reddit']
    datasets = ['wikipedia', 'collegemsg', 'enron']
    datasets = ['wikipedia']

for dataset_name in datasets:
    data_file = os.path.join(PATH_DATASET, f"ml_{dataset_name}.csv")
    if not os.path.exists(data_file):
        print(f"Skipping dataset {dataset_name}: file not found at {data_file}")
        continue

    print(f"\n=== Dataset: {dataset_name} ===")
    graph_df = pd.read_csv(data_file)
    sources = graph_df.u.values
    destinations = graph_df.i.values
    edge_idxs = graph_df.idx.values
    labels = graph_df.label.values
    timestamps = graph_df.ts.values

    #graph_df = graph_df.head(1000)
    val_time, test_time = list(np.quantile(graph_df.ts, [0.70, 0.85]))

    #train_mask = timestamps <= test_time
    #test_mask = timestamps > test_time
    #val_mask = np.logical_and(timestamps <= test_time, timestamps > val_time)
    
    # much better configuration for training, validation, and testing splits 
    # means training has access to events occurring between 70% and 85% of the timeline.
    # the previous configurarion has already seen much more recent interactions than intended
    train_mask = timestamps <= val_time
    val_mask = (timestamps > val_time) & (timestamps <= test_time)
    test_mask = timestamps > test_time

    train_edges = EdgeDataset(
        sources[train_mask],
        destinations[train_mask],
        timestamps[train_mask],
        edge_idxs[train_mask],
        labels[train_mask],
    )

    validation_edges = EdgeDataset(
        sources[val_mask], destinations[val_mask],
        timestamps[val_mask], edge_idxs[val_mask],
        labels[val_mask]
    )
    
    test_edges = EdgeDataset(
        sources[test_mask],
        destinations[test_mask],
        timestamps[test_mask],
        edge_idxs[test_mask],
        labels[test_mask],
    )

    graph_train = GraphStorage(
        sources[train_mask],
        destinations[train_mask],
        timestamps[train_mask],
        edge_idxs=edge_idxs[train_mask]
    )

    if split_masks == "expanded":
        graph_validation = GraphStorage(
            sources[timestamps <= test_time],
            destinations[timestamps <= test_time],
            timestamps[timestamps <= test_time],
            edge_idxs=edge_idxs[timestamps <= test_time]
        )

        graph_test = GraphStorage(sources[test_mask], destinations[test_mask], timestamps[test_mask], edge_idxs[edge_idxs[test_mask]])

    elif split_masks == "isolated":
    
        graph_validation = GraphStorage(
            sources[val_mask],
            destinations[val_mask],
            timestamps[val_mask],
            edge_idxs=edge_idxs[val_mask]
        )

        graph_test = GraphStorage(
            sources[test_mask],
            destinations[test_mask],
            timestamps[test_mask],
            edge_idxs=edge_idxs[test_mask]
        )
        
    else:
        print("not strategy for masking")

    all_nodes = set(sources) | set(destinations)
    max_node_id = max(all_nodes) if all_nodes else 0
    NUM_NODES = int(max_node_id) + 1
    PAD_NODE = NUM_NODES

    print("Num nodes:", NUM_NODES)
    print("Max : ", max_node_id)

    train_sampler = TemporalNeighborSampler(
        graph_train, num_neighbors=num_neighbors, pad_node=PAD_NODE)
    
    validation_sampler = TemporalNeighborSampler(
        graph_validation, num_neighbors=num_neighbors, pad_node=PAD_NODE)

    test_sampler = TemporalNeighborSampler(
        graph_test, num_neighbors=num_neighbors, pad_node=PAD_NODE
    )

    validation_dataset = TemporalWalkLinkDataset(
        validation_edges,
        graph_validation,
        validation_sampler,
        num_nodes=NUM_NODES,
        is_fordward=True
    )
   
    test_dataset = TemporalWalkLinkDataset(
        test_edges,
        graph_test, 
        test_sampler,
        num_nodes=NUM_NODES,
        is_fordward=False
    )

    validation_loader = DataLoader(
        validation_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_temporal_walk_link,
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_temporal_walk_link,
    )


    trajectory_index = ObservedTrajectoryMix(
        sources=train_edges.sources,
        destinations=train_edges.destinations,
        timestamps=train_edges.timestamps,        
    )


    for mode in modes:
        '''
        train_dataset = TemporalWalkSupervisionDataset(
            train_data,
            graph_train,
            sampler_train,
            num_nodes=NUM_NODES,
            supervision_mode=mode,
        )
        '''
        train_dataset = TemporalWalkSupervisionDataDriven(
            edge_dataset=train_edges,
            graph=graph_train,
            sampler=train_sampler,
            num_nodes=NUM_NODES,
            trajectory_index=trajectory_index,
            supervision_mode=mode,
            beta=beta,
            is_fordward=True, # training with positive context
            lam_bda=lam_bda, # 0.5 is a reasonable default for balancing temporal and structural information
            smoothing=1e-3,
        )

        train_loader = DataLoader(
            train_dataset,
            batch_size=batch_size,
            shuffle=True,
            collate_fn=collate_temporal_walk_link,
        )

        experiment = os.path.join(experiment_root, dataset_name)
        experiment_ = ensure_directory(experiment)

        for lambda_walk, lambda_link in zip(lambda_walks, lambda_links):
            auc_scores = []
            ap_scores = []
            
            output = f"Model params:\n"
            output = output + f"\tSupervision_mode: {mode}, beta: {beta}, lambda balanced: {lam_bda},  lambda_walk: {lambda_walk}, lambda_link: {lambda_link}, split_masks: {split_masks}\n"  
            output = output + f"\tModel dim: {embedding_dim}, time_dim: {time_dim}, hidden_dim: {hidden_dim}, dropout: {dropout}\n"            
            output = output + f"\tConfig model epochs: {epochs}, batch_size: {batch_size}, K neighbors: {num_neighbors}\n"
            
            id_md5 = generate_md5_id(output)
            experiment = os.path.join(experiment_, id_md5)
            if os.path.isdir(experiment):
                print(f"Experiment with same parameters already exists: {id_md5}. Skipping...")
                continue

            experiment = ensure_directory(experiment)

            output = output + f"\tDate: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n"
            output = output + f"\tSaved: {experiment}"
            
            print(output)

            with open(f"{experiment}/parameters.txt", "w") as file:
                file.write(output)

            for run_idx in range(n_runs):
                set_seed(2020 + run_idx)
                print(f"\nRun {run_idx + 1}/{n_runs}...")

                time_encoder = build_time_encoder(time_encoder_type, time_dim)

                model = TemporalWalkEncoder(
                    num_nodes=NUM_NODES,
                    embedding_dim=embedding_dim,
                    time_dim=time_dim,
                    hidden_dim=hidden_dim,
                    pad_node=PAD_NODE, 
                    dropout=dropout,
                    debug=False,
                    time_encoder=time_encoder
                ).to(device)

                time_parameter_ids = {id(p) for p in model.time_encoder.parameters()}
                model_parameters = [
                    parameter for parameter in model.parameters()
                    if id(parameter) not in time_parameter_ids
                ]

                #optimizer = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=1e-4)

                optimizer = torch.optim.AdamW([
                    {
                        "params": model.time_encoder.parameters(),
                        "lr": time_learning_rate
                    },
                    {
                        "params": model_parameters,
                        "lr": learning_rate
                    }
                    ],
                    weight_decay=weight_decay,
                ) 

                link_criterion = nn.BCEWithLogitsLoss()

                path_plot = os.path.join(
                    experiment / "training",
                    f"gradient_cosine_walk_{mode}_{lambda_walk}_link_{lambda_link}_run_{run_idx}.png",
                )

                train_walk_policy(
                    model,
                    train_loader,
                    validation_loader,
                    device=device,
                    output_directory=experiment / "training",
                    optimizer=optimizer,
                    link_criterion=link_criterion,
                    epochs=epochs,
                    lambda_walk=lambda_walk,
                    lambda_link=lambda_link,
                    supervision_mode=mode,
                    time_encoder_type=time_encoder_type,
                    track_gradients=track_gradients,
                    gradient_plot_path=path_plot,
                    gradient_every=10,
                    temperature=1.2,
                    label_smoothing=0.0,
                    debug=False,
                )

                metrics = evaluate_link_prediction(model, test_loader, device)

                auc_scores.append(metrics["auc"])
                ap_scores.append(metrics["ap"])

            mean_auc = np.mean(auc_scores)
            std_auc = np.std(auc_scores, ddof=1)
            mean_ap = np.mean(ap_scores)
            std_ap = np.std(ap_scores, ddof=1)

            print(f"Summary for {dataset_name} | {mode} | lambda_walk={lambda_walk} | lambda_link={lambda_link}")
            print(f"Testing:")
            print(f"  AUC mean ± std: {mean_auc:.4f} ± {std_auc:.4f}")
            print(f"  AP  mean ± std: {mean_ap:.4f} ± {std_ap:.4f}")

