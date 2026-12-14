import os
import numpy as np
import pandas as pd
import random

import math
from pathlib import Path
from typing import  Optional, Sequence, Union

import torch
from torch.utils.data import DataLoader
from torch import Tensor
import torch_geometric.transforms as T
import torch.nn as nn
import torch.nn.functional as F

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.graph import GraphStorage
from utils.sampler import TemporalNeighborSampler
from utils.data_processing import EdgeDataset
from model.time_encoder import TimeEncoder, build_time_encoder
from utils.data_processing import get_data, Graph, TemporalWalkSupervisionDataset, TemporalWalkDataset, TemporalWalkLinkDataset
from utils.data_processing import collate_temporal_walk, collate_temporal_walk_link
from sklearn.metrics import roc_auc_score, average_precision_score
from utils.plots import *
from utils.util import gradient_direction_stats
from utils.md5 import *
from model.atlas import TemporalWalkEncoder, TemporalWalkEncoderFixed
from training.trainer import evaluate_link_prediction, train_walk_policy


from utils.loader import load_loaders, AtlasLoaders

if torch.cuda.is_available():
    dev = 'cuda'
else:
    dev = 'cpu'
   
device = torch.device(dev)

def set_seed(seed=2020):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def ensure_directory(path: str) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path
  

#PATH_DATASET = '/exp-local/steve/datasets/temporal/ml_preprocess/'
PATH_DATASET = './data/'


random.seed(2020)

batch_size = 64
num_neighbors = 30
embedding_dim = 32 #16 # 32 
time_dim = 16 #8  # 16
hidden_dim = 128 #64 # 128
dropout = 0.1 # 0.2  # 0.1

modes = ["earliest", "sampled", "soft"]
modes = ["soft"]
mode = 'soft'

track_gradients = True
epochs = 7

split_masks = "isolated"
#split_masks = "expanded" 


lambda_walks = [0] # 0.3 # auxiliary task
lambda_links = [1] # 0.7 # main task

lambda_walks = [0.1, 0.2, 0.3, 0.5, 0.7, 0.9] # 0.3 # auxiliary task
lambda_links = [0.9, 0.8, 0.7, 0.5, 0.3, 0.1] # 0.7 # main task

lambda_walks = [0.0, 0.1, 0.2, 0.3, 0.5, 0.7] # 0.3 # auxiliary task
lambda_links = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0] # 0.7 # main task

lambda_walks = [0.1] # 0.3 # auxiliary task
lambda_links = [1] # 0.7 # main task

learning_rate = 2e-4
time_learning_rate = 1e-4
weight_decay = 1e-4
  
experiment_root = "results/experiments/supervised/ablation"
experiment_root = ensure_directory(experiment_root)

optimizer = None
time_encoder_type = "atlas"
testing_mode = True # get 10k observations

beta = -1 #0.001 # -1 quer dezir que vai escolher da media de betas, 0.001

if testing_mode:
    n_runs = 1
    epochs = 5
    datasets = ['wikipedia']
else:
    n_runs = 5
    epochs = 8
    #datasets = ['wikipedia', 'enron', 'taobao', 'collegemsg', 'mooc', 'reddit']
    #datasets = ['collegemsg', 'enron', 'mooc', 'reddit']
    #datasets = ['mooc', 'reddit']
    datasets = ['wikipedia']

for dataset_name in datasets:
    data_file = os.path.join(PATH_DATASET, f"ml_{dataset_name}.csv")
    if not os.path.exists(data_file):
        print(f"Skipping dataset {dataset_name}: file not found at {data_file}")
        continue

    print(f"\n=== Dataset: {dataset_name} ===")
    #load_data(PATH_DATASET, dataset_name)
    graph_df = pd.read_csv('{}/ml_{}.csv'.format(PATH_DATASET, dataset_name))

    loaders = load_loaders(
        path_file=PATH_DATASET,
        dataset_name=dataset_name,
        batch_size=batch_size,
        num_neighbors=num_neighbors,
        supervision_mode=mode,
        type_context="supervision",
        split_masks=split_masks,
        num_workers=4,
        testing_mode=testing_mode,
        beta=beta
    )

    print(
        f"Loader sizes: train={len(loaders.train_loader.dataset)}, "
        f"validation={len(loaders.validation_loader.dataset)}, "
        f"test={len(loaders.test_loader.dataset)}"
    )

    experiment = os.path.join(experiment_root, dataset_name)
    experiment_ = ensure_directory(experiment)

    i = 0 
    for lambda_walk, lambda_link in zip(lambda_walks, lambda_links):
        auc_scores = []
        ap_scores = []

        output = f"Model params:\n"
        output = output + f"Device used: {device}\n"
        output = output + f"\tSupervision_mode: {mode}, beta: {beta}, lambda_walk: {lambda_walk}, lambda_link: {lambda_link}, split_masks: {split_masks}\n"  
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
                num_nodes=loaders.num_nodes,
                embedding_dim=embedding_dim,
                time_dim=time_dim,
                pad_node=loaders.pad_node,
                debug=False,
                time_encoder=time_encoder
                #use_pool_context=False
            ).to(device)

            time_parameter_ids = {id(p) for p in model.time_encoder.parameters()}
            model_parameters = [
                parameter for parameter in model.parameters()
                if id(parameter) not in time_parameter_ids
            ]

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
                loaders.train_loader,
                loaders.validation_loader,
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
                label_smoothing=0.05,
                debug=False,
            )

            metrics = evaluate_link_prediction(model, loaders.test_loader, device)
                            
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

# the same experiment flow as the original
# the evaluation-safe changes:
#   - uses the full temporal graph for evaluation
#   - avoids crashing when the evaluation loader is empty
#   - returns NaN metrics instead of failing