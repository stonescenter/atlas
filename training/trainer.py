import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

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
from model.atlas import TemporalWalkEncoder


@torch.no_grad()
def  evaluate_link_prediction(model, loader, device):
    model.eval()

    all_scores = []
    all_labels = []

    for batch in loader:
        src = batch["src"].long().to(device)
        dst = batch["dst"].long().to(device)
        neg_dst = batch["neg_dst"].long().to(device)

        pos_neighbors = batch["pos_neighbors"].long().to(device)
        pos_deg_current = batch["pos_deg_current"].float().to(device)
        pos_deg_neighbors = batch["pos_deg_neighbors"].float().to(device)
        pos_delta_t = batch["pos_delta_t"].float().to(device)
        pos_mask = batch["pos_mask"].bool().to(device)

        neg_neighbors = batch["neg_neighbors"].long().to(device)
        neg_deg_current = batch["neg_deg_current"].float().to(device)
        neg_deg_neighbors = batch["neg_deg_neighbors"].float().to(device)
        neg_delta_t = batch["neg_delta_t"].float().to(device)
        neg_mask = batch["neg_mask"].bool().to(device)

        _, pos_score = model(
            src,
            dst,
            pos_neighbors,
            pos_deg_current,
            pos_deg_neighbors,
            pos_delta_t,
            pos_mask,
        )

        _, neg_score = model(
            src,
            neg_dst,
            neg_neighbors,
            neg_deg_current,
            neg_deg_neighbors,
            neg_delta_t,
            neg_mask,
        )

        scores = torch.cat([pos_score, neg_score], dim=0)
        labels = torch.cat([
            torch.ones_like(pos_score),
            torch.zeros_like(neg_score),
        ], dim=0)

        scores = torch.sigmoid(scores)

        all_scores.append(scores.cpu())
        all_labels.append(labels.cpu())

    #print("Scores:", len(all_scores))
    #print("Labels:", len(all_labels))

    if not all_scores or not all_labels:
        print("Warning: evaluation loader produced no examples; returning NaN metrics.")
        return {"auc": float("nan"), "ap": float("nan")}

    y_score = torch.cat(all_scores).numpy()
    y_true = torch.cat(all_labels).numpy()

    auc = roc_auc_score(y_true, y_score)
    ap = average_precision_score(y_true, y_score)

    return {
        "auc": float(auc),
        "ap": float(ap),
    }

def  train_walk_policy(
    model, 
    train_loader,
    val_loader,
    device,
    output_directory,
    optimizer,
    link_criterion,
    epochs=20,
    lambda_walk=0.5,  
    lambda_link=0.5,    
    supervision_mode="earliest",
    time_encoder_type="atlas",
    track_gradients=False,
    gradient_plot_path=None,
    temperature=1.0, 
    label_smoothing=0.05,
    gradient_every=1, 
    gradient_clip=1.0,
    debug=False
):

    assert supervision_mode in {
        "earliest",
        "sampled",
        "soft",
    }

    output_directory = ensure_directory(output_directory)
    ################################################
    
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=5,
        min_lr=1e-6,
    )

    checkpoint_path = output_directory / "atlas_downstream_best.pt"
    best_validation_ap = -float("inf")

    gradient_history = []
    global_step = 0

    for epoch in range(epochs):
        model.train()

        total_loss = 0.0
        total_walk = 0.0
        total_link = 0.0

        epoch_scores = []
        epoch_labels = []

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)

            previous_nodes = batch["src"].long().to(device)
            current_nodes = batch["dst"].long().to(device)
            neg_dst = batch["neg_dst"].long().to(device)

            # positive context is used for walk policy learning
            pos_neighbors = batch["pos_neighbors"].long().to(device)
            pos_deg_current = batch["pos_deg_current"].long().to(device)
            pos_deg_neighbors = batch["pos_deg_neighbors"].long().to(device)
            pos_delta_t = batch["pos_delta_t"].float().to(device)
            pos_mask = batch["pos_mask"].bool().to(device)

            # negative context is used for link prediction learning
            neg_neighbors = batch["neg_neighbors"].long().to(device)
            neg_deg_current = batch["neg_deg_current"].long().to(device)
            neg_deg_neighbors = batch["neg_deg_neighbors"].long().to(device)
            neg_delta_t = batch["neg_delta_t"].float().to(device)
            neg_mask = batch["neg_mask"].bool().to(device)

            walk_logits, pos_score = model(
                previous_nodes,
                current_nodes,
                pos_neighbors,
                pos_deg_current,
                pos_deg_neighbors,
                pos_delta_t,
                pos_mask,
            )

            walk_logits = walk_logits.masked_fill(~pos_mask, -1e9)

            # Experiments 1 and 2
            if supervision_mode in {"earliest", "sampled"}:
            #if supervision_mode in {"observed_hard", "observed_sampled"}:
                target_idx = batch["target_idx"].long().to(device)
                # For the observed hard/sample modes, the supervision target is already
                # a categorical target derived from empirical counts. We keep the loss hard
                # and avoid extra label smoothing here, which otherwise dilutes the signal.
                walk_loss = F.cross_entropy(
                    walk_logits / temperature,
                    target_idx,
                    label_smoothing=label_smoothing,
                )

            # Experiment 3
            elif supervision_mode == "soft":
            #elif supervision_mode == "observed_soft":
                # distribution probabilities over neighbors
                target_probs = batch["target_probs"].float().to(device)
                
                if target_probs.ndim != 2:
                    target_probs = target_probs.unsqueeze(0)

                if target_probs.shape[1] != walk_logits.shape[1]:
                    target_probs = target_probs[:, : walk_logits.shape[1]]
                    if target_probs.shape[1] < walk_logits.shape[1]:
                        pad = torch.zeros(
                            (target_probs.shape[0], walk_logits.shape[1] - target_probs.shape[1]),
                            dtype=target_probs.dtype,
                            device=target_probs.device,
                        )
                        target_probs = torch.cat([target_probs, pad], dim=1)

                valid_mask = pos_mask.to(target_probs.dtype)
                target_probs = target_probs * valid_mask
                target_probs = target_probs / (target_probs.sum(dim=-1, keepdim=True) + 1e-12)

                '''
                total = target_probs.sum(dim=-1, keepdim=True)
                needs_fallback = (total <= 1e-12).squeeze(-1)

                if needs_fallback.any():
                    fallback_mass = valid_mask.sum(dim=-1, keepdim=True).clamp_min(1)
                    fallback = torch.where(
                        valid_mask,
                        1.0 / fallback_mass,
                        torch.zeros_like(target_probs),
                    )
                    target_probs = torch.where(
                        needs_fallback.unsqueeze(-1),
                        fallback,
                        target_probs,
                    )
                '''

                log_probs = F.log_softmax(walk_logits / temperature, dim=-1)
                walk_loss = F.kl_div(log_probs, target_probs, reduction="batchmean")

            # negative edge: (src, neg_dst, t)
            _, neg_score = model(
                previous_nodes,
                neg_dst,
                neg_neighbors,
                neg_deg_current,
                neg_deg_neighbors,
                neg_delta_t,
                neg_mask,
            )

            pos_labels = torch.ones_like(pos_score)
            neg_labels = torch.zeros_like(neg_score)
            link_loss = ( 
                link_criterion(pos_score, pos_labels) +  
                link_criterion(neg_score, neg_labels))
            
            loss = ( lambda_walk * walk_loss + lambda_link * link_loss)

            if track_gradients and global_step % gradient_every == 0:
                grad_stats = gradient_direction_stats(model, walk_loss, link_loss)
                grad_stats["step"] = global_step
                grad_stats["epoch"] = epoch
                gradient_history.append(grad_stats)

            loss.backward()

            # avoid exploding gradients by clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            total_walk += walk_loss.item()
            total_link += link_loss.item()

            scores = torch.cat([pos_score, neg_score], dim=0)
            labels = torch.cat([pos_labels, neg_labels], dim=0)

            epoch_scores.append(torch.sigmoid(scores).detach().cpu())
            epoch_labels.append(labels.detach().cpu())

            global_step += 1

        n = max(len(train_loader), 1)
        y_score = torch.cat(epoch_scores).numpy()
        y_true = torch.cat(epoch_labels).numpy()

        auc = roc_auc_score(y_true, y_score)
        ap = average_precision_score(y_true, y_score)

        grad_msg = ""
        if track_gradients and gradient_history:
            epoch_cosines = [
                row["cosine"]
                for row in gradient_history
                if row["epoch"] == epoch and not np.isnan(row["cosine"])
            ]
            if epoch_cosines:
                grad_msg = f" | GradCos {np.mean(epoch_cosines):.4f}"

        print(
            f"Epoch {epoch:03d} "
            f"| Total {total_loss/n:.4f} " 
            f"| Walk loss {total_walk/n:.4f} "
            f"| Link loss {total_link/n:.4f} "
            f"| AUC {auc:.4f} "
            f"| AP {ap:.4f}"
            f"{grad_msg}"
        )

    val_metrics = evaluate_link_prediction(model, val_loader, device)
    scheduler.step(val_metrics["ap"])

    if track_gradients and gradient_plot_path is not None:
        try:
            plot_gradient_directions(gradient_history, gradient_plot_path)
            #print(f"Gradient direction plot saved to {gradient_plot_path}")
        except Exception as exc:
            print(f"Warning: could not save gradient plot to {gradient_plot_path}: {exc}")

    if val_metrics["ap"] > best_validation_ap:
        best_validation_ap = val_metrics["ap"]
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "validation": val_metrics,
                "model_configuration": {
                    "num_nodes": model.embedding.num_embeddings - 1,
                    "embedding_dim": model.embedding.embedding_dim,
                    "time_dim": model.time_encoder.dimension,
                    "hidden_dim": model.walk_head.in_features,
                    "pad_node": model.embedding.padding_idx,
                    "time_encoder_type": time_encoder_type,
                },
            },
            checkpoint_path,
        )

    print(
        "Validation:\n "
        f"| AUC {val_metrics['auc']:.4f} "
        f"| AP {val_metrics['ap']:.4f}"
    )

    return gradient_history, checkpoint_path


def train_walk_policy_uncertainty(
    model, 
    train_loader,
    val_loader,
    device,
    output_directory,
    optimizer,
    link_criterion,
    epochs=20,
    lambda_walk=1.0,  
    lambda_link=1.0,    
    supervision_mode="earliest",
    time_encoder_type="atlas",
    track_gradients=False,
    gradient_plot_path=None,
    temperature=1.0, 
    label_smoothing=0.05,
    gradient_every=1,
    gradient_clip=1.0,
    debug=False
):
    assert supervision_mode in {
        "earliest",
        "sampled",
        "soft",
    }

    ################################################
    
    output_directory = ensure_directory(output_directory)

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=5,
        min_lr=1e-6,
    )

    checkpoint_path = output_directory / "atlas_downstream_best.pt"
    best_validation_ap = -float("inf")

    gradient_history = []
    global_step = 0

    for epoch in range(epochs):
        model.train()

        total_loss = 0.0
        total_walk = 0.0
        total_link = 0.0

        epoch_scores = []
        epoch_labels = []

        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)

            previous_nodes = batch["src"].long().to(device)
            current_nodes = batch["dst"].long().to(device)
            neg_dst = batch["neg_dst"].long().to(device)

            # positive context
            pos_neighbors = batch["pos_neighbors"].long().to(device)
            pos_deg_current = batch["pos_deg_current"].long().to(device)
            pos_deg_neighbors = batch["pos_deg_neighbors"].long().to(device)
            pos_delta_t = batch["pos_delta_t"].float().to(device)
            pos_mask = batch["pos_mask"].bool().to(device)

            # negative context
            neg_neighbors = batch["neg_neighbors"].long().to(device)
            neg_deg_current = batch["neg_deg_current"].long().to(device)
            neg_deg_neighbors = batch["neg_deg_neighbors"].long().to(device)
            neg_delta_t = batch["neg_delta_t"].float().to(device)
            neg_mask = batch["neg_mask"].bool().to(device)

            walk_logits, pos_score = model(
                previous_nodes,
                current_nodes,
                pos_neighbors,
                pos_deg_current,
                pos_deg_neighbors,
                pos_delta_t,
                pos_mask,
            )

            walk_logits = walk_logits.masked_fill(~pos_mask, -1e9)

            # Experiments 1 and 2
            if supervision_mode in {"earliest", "sampled"}:
                target_idx = batch["target_idx"].long().to(device)
                #walk_loss = F.cross_entropy(walk_logits, target_idx)
                walk_loss = F.cross_entropy(
                    walk_logits / temperature,
                    target_idx, 
                    label_smoothing=label_smoothing
                )

            # Experiment 3
            elif supervision_mode == "soft":
                # distribution probabilities over neighbors
                target_probs = batch["target_probs"].float().to(device)

                if target_probs.ndim != 2:
                    target_probs = target_probs.unsqueeze(0)
                if target_probs.shape[1] != walk_logits.shape[1]:
                    target_probs = target_probs[:, : walk_logits.shape[1]]
                    if target_probs.shape[1] < walk_logits.shape[1]:
                        pad = torch.zeros(
                            (target_probs.shape[0], walk_logits.shape[1] - target_probs.shape[1]),
                            dtype=target_probs.dtype,
                            device=target_probs.device,
                        )
                        target_probs = torch.cat([target_probs, pad], dim=1)
                valid_mask = pos_mask.to(target_probs.dtype)
                target_probs = target_probs * valid_mask
                target_probs = target_probs / (target_probs.sum(dim=-1, keepdim=True) + 1e-12)

                # q x log(\phi)
                log_probs = F.log_softmax(walk_logits / temperature, dim=-1)
                walk_loss = F.kl_div(log_probs, target_probs, reduction="batchmean")

            # negative edge: (src, neg_dst, t)
            _, neg_score = model(
                previous_nodes,
                neg_dst,
                neg_neighbors,
                neg_deg_current,
                neg_deg_neighbors,
                neg_delta_t,
                neg_mask,
            )

            pos_labels = torch.ones_like(pos_score)
            neg_labels = torch.zeros_like(neg_score)
            link_loss = ( link_criterion(pos_score, pos_labels) +  link_criterion(neg_score, neg_labels))

            # -----------------------------------------
            # Uncertainty-weighted multi-task loss
            # 

            walk_precision = torch.exp(-model.log_var_walk)
            link_precision = torch.exp(-model.log_var_link)

            loss = (
                0.5 * walk_precision * walk_loss +
                0.5 * model.log_var_walk +
                0.5 * link_precision * link_loss +
                0.5 * model.log_var_link
            )

            if track_gradients and global_step % gradient_every == 0:
                grad_stats = gradient_direction_stats(model, walk_loss, link_loss)
                grad_stats["step"] = global_step
                grad_stats["epoch"] = epoch
                gradient_history.append(grad_stats)

            #optimizer.zero_grad()
            loss.backward()

            # avoid exploding gradients by clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=gradient_clip)
            optimizer.step()

            total_loss += loss.item()
            total_walk += walk_loss.item()
            total_link += link_loss.item()

            scores = torch.cat([pos_score, neg_score], dim=0)
            labels = torch.cat([pos_labels, neg_labels], dim=0)

            epoch_scores.append(torch.sigmoid(scores).detach().cpu())
            epoch_labels.append(labels.detach().cpu())

            global_step += 1 

        n = max(len(train_loader), 1)
        y_score = torch.cat(epoch_scores).numpy()
        y_true = torch.cat(epoch_labels).numpy()

        auc = roc_auc_score(y_true, y_score)
        ap = average_precision_score(y_true, y_score)

        walk_weight = (0.5 * torch.exp(-model.log_var_walk)).item()
        link_weight = (0.5 * torch.exp(-model.log_var_link)).item()
        walk_sigma = torch.exp(0.5 * model.log_var_walk).item()
        link_sigma = torch.exp(0.5 * model.log_var_link).item()

        grad_msg = ""
        if track_gradients and gradient_history:
            epoch_cosines = [
                row["cosine"]
                for row in gradient_history
                if row["epoch"] == epoch and not np.isnan(row["cosine"])
            ]
            if epoch_cosines:
                grad_msg = f" | GradCos {np.mean(epoch_cosines):.4f}"

        print(
            f"Epoch {epoch:03d} "
            f"| Total {total_loss / n:.4f} "
            f"| Walk {total_walk / n:.4f} "
            f"| Link {total_link / n:.4f} "
            f"| w_walk {walk_weight:.4f} "
            f"| w_link {link_weight:.4f} "
            f"| sigma_walk {walk_sigma:.4f} "
            f"| sigma_link {link_sigma:.4f} "
            f"| AUC {auc:.4f} "
            f"| AP {ap:.4f}"
            f"{grad_msg}"
        )
    
    val_metrics = evaluate_link_prediction(model, val_loader, device)

    scheduler.step(val_metrics["ap"])

    if track_gradients and gradient_plot_path is not None:
        try:
            plot_gradient_directions(gradient_history, gradient_plot_path)
            #print(f"Gradient direction plot saved to {gradient_plot_path}")
        except Exception as exc:
            print(f"Warning: could not save gradient plot to {gradient_plot_path}: {exc}")

    if val_metrics["ap"] > best_validation_ap:
        best_validation_ap = val_metrics["ap"]
        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "validation": val_metrics,
                "model_configuration": {
                    "num_nodes": model.embedding.num_embeddings - 1,
                    "embedding_dim": model.embedding.embedding_dim,
                    "time_dim": model.time_encoder.dimension,
                    "hidden_dim": model.walk_head.in_features,
                    "pad_node": model.embedding.padding_idx,
                    "time_encoder_type": time_encoder_type,
                },
            },
            checkpoint_path,
        )

    print(
        "Validation:\n "
        f"| AUC {val_metrics['auc']:.4f} "
        f"| AP {val_metrics['ap']:.4f}"
    )

    return gradient_history, checkpoint_path
