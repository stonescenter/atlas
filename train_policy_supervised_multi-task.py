"""Train and evaluate a multi-task temporal-walk policy model."""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score

from model.atlas import TemporalWalkEncoder
from model.time_encoder import build_time_encoder
from utils.loader import load_loaders
from utils.md5 import generate_md5_id
from utils.plots import plot_gradient_directions
from utils.util import gradient_direction_stats


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="wikipedia", help="Comma-separated dataset names")
    parser.add_argument("--data-path", default="./data/")
    parser.add_argument("--output-directory", default="results/experiments/multi-task")
    parser.add_argument("--save-path", default="bin/temporal_walk_policy_model.pt",
                        help="Save a plain model state dict for a single run")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-neighbors", type=int, default=30)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--embedding-dim", type=int, default=32)
    parser.add_argument("--time-dim", type=int, default=16)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--time-lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--lambda-walk", type=float, default=0.3)
    parser.add_argument("--lambda-link", type=float, default=0.7)
    parser.add_argument("--lambda-walks", type=float, nargs="+", help="Optional walk-weight sweep; link weight is 1 minus each value")
    parser.add_argument("--supervision-mode", default="soft", choices=["earliest", "sampled", "soft"])
    parser.add_argument("--split-masks", default="isolated", choices=["isolated", "expanded"])
    parser.add_argument("--time-encoder", default="atlas", choices=["atlas", "raw_learnable", "fixed_log", "hybrid", "graphmixer"])
    parser.add_argument("--beta", type=float, default=-1.0)
    parser.add_argument("--temperature", type=float, default=1.2)
    parser.add_argument("--label-smoothing", type=float, default=0.05)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--track-gradients", action="store_true")
    parser.add_argument("--gradient-every", type=int, default=10)
    parser.add_argument("--testing-mode", action="store_true")
    parser.add_argument("--seed", type=int, default=2020)
    return parser


def batch_scores(model, batch, device):
    src = batch["src"].long().to(device)
    dst = batch["dst"].long().to(device)
    neg_dst = batch["neg_dst"].long().to(device)
    pos_mask = batch["pos_mask"].bool().to(device)
    walk_logits, pos_score = model(
        src, dst, batch["pos_neighbors"].long().to(device),
        batch["pos_deg_current"].float().to(device),
        batch["pos_deg_neighbors"].float().to(device),
        batch["pos_delta_t"].float().to(device), pos_mask,
    )
    _, neg_score = model(
        src, neg_dst, batch["neg_neighbors"].long().to(device),
        batch["neg_deg_current"].float().to(device),
        batch["neg_deg_neighbors"].float().to(device),
        batch["neg_delta_t"].float().to(device),
        batch["neg_mask"].bool().to(device),
    )
    return walk_logits, pos_score, neg_score, pos_mask


def walk_supervision_loss(batch, logits, mask, mode, temperature, label_smoothing, device):
    logits = logits.masked_fill(~mask, -1e9) / temperature
    if mode in {"earliest", "sampled"}:
        target = batch["target_idx"].long().to(device)
        return F.cross_entropy(logits, target, label_smoothing=label_smoothing)

    target = batch["target_probs"].float().to(device)
    if target.shape != logits.shape:
        raise ValueError(f"Target shape {target.shape} does not match logits {logits.shape}")
    target = target * mask.to(target.dtype)
    target = target / target.sum(dim=-1, keepdim=True).clamp_min(1e-12)
    return F.kl_div(F.log_softmax(logits, dim=-1), target, reduction="batchmean")


@torch.no_grad()
def evaluate_link_prediction(model, loader, device):
    model.eval()
    scores, labels = [], []
    for batch in loader:
        _, pos_score, neg_score, _ = batch_scores(model, batch, device)
        scores.append(torch.sigmoid(torch.cat((pos_score, neg_score))).cpu())
        labels.append(torch.cat((torch.ones_like(pos_score), torch.zeros_like(neg_score))).cpu())
    if not scores:
        return {"auc": float("nan"), "ap": float("nan")}
    y_score = torch.cat(scores).numpy()
    y_true = torch.cat(labels).numpy()
    return {
        "auc": float(roc_auc_score(y_true, y_score)),
        "ap": float(average_precision_score(y_true, y_score)),
    }


def train_walk_policy(model, train_loader, val_loader, device, optimizer, args, run_directory, model_configuration):
    criterion = nn.BCEWithLogitsLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5, min_lr=1e-6,
    )
    checkpoint_path = run_directory / "atlas_downstream_best.pt"
    best_ap = -float("inf")
    checkpoint_saved = False
    gradient_history = []
    global_step = 0

    for epoch in range(args.epochs):
        model.train()
        losses = np.zeros(3, dtype=float)
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            logits, pos_score, neg_score, pos_mask = batch_scores(model, batch, device)
            walk_loss = walk_supervision_loss(
                batch, logits, pos_mask, args.supervision_mode,
                args.temperature, args.label_smoothing, device,
            )
            link_loss = criterion(pos_score, torch.ones_like(pos_score)) + criterion(
                neg_score, torch.zeros_like(neg_score),
            )
            loss = args.lambda_walk * walk_loss + args.lambda_link * link_loss
            if args.track_gradients and global_step % args.gradient_every == 0:
                stats = gradient_direction_stats(model, walk_loss, link_loss)
                gradient_history.append({**stats, "step": global_step, "epoch": epoch})
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
            optimizer.step()
            losses += (loss.item(), walk_loss.item(), link_loss.item())
            global_step += 1

        metrics = evaluate_link_prediction(model, val_loader, device)
        if np.isfinite(metrics["ap"]):
            scheduler.step(metrics["ap"])
        if np.isfinite(metrics["ap"]) and metrics["ap"] > best_ap:
            best_ap = metrics["ap"]
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "validation": metrics,
                "model_configuration": model_configuration,
            }, checkpoint_path)
            checkpoint_saved = True
        average = losses / max(len(train_loader), 1)
        print(
            f"Epoch {epoch:03d} | Total {average[0]:.4f} | Walk loss {average[1]:.4f} "
            f"| Link loss {average[2]:.4f} | Val AUC {metrics['auc']:.4f} | Val AP {metrics['ap']:.4f}"
        )

    if args.track_gradients and gradient_history:
        plot_gradient_directions(gradient_history, run_directory / "gradient_cosine.png")
    if not checkpoint_saved:
        raise RuntimeError("No valid validation checkpoint was produced; check the validation split")
    return checkpoint_path


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.runs < 1 or args.epochs < 1 or args.gradient_every < 1:
        raise ValueError("runs, epochs, and gradient-every must be positive")
    if args.temperature <= 0:
        raise ValueError("temperature must be positive")
    weights = ([(weight, 1.0 - weight) for weight in args.lambda_walks]
               if args.lambda_walks else [(args.lambda_walk, args.lambda_link)])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    datasets = [name.strip() for name in args.dataset.split(",") if name.strip()]
    if not datasets:
        raise ValueError("At least one dataset is required")

    for dataset_name in datasets:
        data_file = Path(args.data_path) / f"ml_{dataset_name}.csv"
        if not data_file.is_file():
            raise FileNotFoundError(data_file)
        for lambda_walk, lambda_link in weights:
            args.lambda_walk, args.lambda_link = lambda_walk, lambda_link
            config = vars(args).copy()
            config["dataset"] = dataset_name
            config["data_path"] = str(Path(args.data_path).resolve())
            experiment_id = generate_md5_id(json.dumps(config, sort_keys=True))
            experiment_dir = Path(args.output_directory) / dataset_name / experiment_id
            experiment_dir.mkdir(parents=True, exist_ok=True)
            (experiment_dir / "parameters.json").write_text(json.dumps(config, indent=2, sort_keys=True) + "\n")
            print(f"Dataset {dataset_name} | walk={lambda_walk} link={lambda_link} | {experiment_dir}")
            auc_scores, ap_scores = [], []

            for run_idx in range(args.runs):
                set_seed(args.seed + run_idx)
                loaders = load_loaders(
                    path_file=args.data_path, dataset_name=dataset_name,
                    batch_size=args.batch_size, num_neighbors=args.num_neighbors,
                    supervision_mode=args.supervision_mode, split_masks=args.split_masks,
                    num_workers=args.num_workers, testing_mode=args.testing_mode, beta=args.beta,
                )
                if not loaders.train_loader.dataset or not loaders.validation_loader.dataset or not loaders.test_loader.dataset:
                    raise RuntimeError("A train, validation, or test split has no usable examples")
                model_configuration = {
                    "num_nodes": loaders.num_nodes,
                    "embedding_dim": args.embedding_dim,
                    "time_dim": args.time_dim,
                    "hidden_dim": args.hidden_dim,
                    "pad_node": loaders.pad_node,
                    "dropout": args.dropout,
                    "time_encoder_type": args.time_encoder,
                }
                model = TemporalWalkEncoder(
                    num_nodes=loaders.num_nodes, embedding_dim=args.embedding_dim,
                    time_dim=args.time_dim, hidden_dim=args.hidden_dim,
                    pad_node=loaders.pad_node, dropout=args.dropout,
                    time_encoder=build_time_encoder(args.time_encoder, args.time_dim),
                ).to(device)
                if args.time_lr is None:
                    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
                else:
                    time_parameters = list(model.time_encoder.parameters())
                    time_ids = {id(parameter) for parameter in time_parameters}
                    other_parameters = [parameter for parameter in model.parameters() if id(parameter) not in time_ids]
                    optimizer = torch.optim.AdamW([
                        {"params": time_parameters, "lr": args.time_lr},
                        {"params": other_parameters, "lr": args.lr},
                    ], weight_decay=args.weight_decay)

                run_directory = experiment_dir / f"run_{run_idx + 1}"
                run_directory.mkdir(exist_ok=True)
                checkpoint_path = train_walk_policy(
                    model, loaders.train_loader, loaders.validation_loader, device,
                    optimizer, args, run_directory, model_configuration,
                )
                checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
                model.load_state_dict(checkpoint["model_state_dict"])
                if args.save_path and len(datasets) == len(weights) == args.runs == 1:
                    save_path = Path(args.save_path)
                    save_path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save(model.state_dict(), save_path)
                    print(f"Saved model to {save_path}")
                metrics = evaluate_link_prediction(model, loaders.test_loader, device)
                auc_scores.append(metrics["auc"])
                ap_scores.append(metrics["ap"])
                print(f"Run {run_idx + 1}/{args.runs} | Test AUC {metrics['auc']:.4f} | Test AP {metrics['ap']:.4f}")

            summary = {
                "auc_mean": float(np.mean(auc_scores)),
                "auc_std": float(np.std(auc_scores, ddof=1)) if args.runs > 1 else 0.0,
                "ap_mean": float(np.mean(ap_scores)),
                "ap_std": float(np.std(ap_scores, ddof=1)) if args.runs > 1 else 0.0,
            }
            (experiment_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
            print(f"Summary {dataset_name}: {summary}")


if __name__ == "__main__":
    main()
