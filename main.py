import argparse
import csv
import os
import random

import torch
import torch.nn as nn
from torch import optim

from config import config
from models.encoder import TransformerClassifier
from train.trainer import train, evaluate
from utils.data import build_dataset


def seed_everything(seed):
    random.seed(seed)
    torch.manual_seed(seed)  # Seeds CPU and all CUDA devices


def parse_args():
    parser = argparse.ArgumentParser(description="Train the AG News Transformer classifier")
    parser.add_argument("--seed", type=int, default=0, help="Seed for init, shuffling and dropout")
    norm = parser.add_mutually_exclusive_group()
    # default=None: without an explicit flag, config.py's use_dyt decides
    norm.add_argument("--use-dyt", dest="use_dyt", action="store_true", default=None,
                      help="Use Dynamic Tanh normalization (overrides config.py)")
    norm.add_argument("--use-layernorm", dest="use_dyt", action="store_false",
                      help="Use Layer Normalization (overrides config.py)")
    parser.add_argument("--epochs", type=int, default=None, help="Override the epoch count from config.py")
    return parser.parse_args()


def resolve_config(config, args):
    resolved = dict(config)  # CLI flags override config.py only when explicitly supplied
    if args.use_dyt is not None:
        resolved["use_dyt"] = args.use_dyt
    if args.epochs is not None:
        resolved["epochs"] = args.epochs
    return resolved


def run(config, args):
    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, val_loader, test_loader, vocab_size, pad_idx = build_dataset(
        config["batch_size"], config["max_len"], seed=args.seed
    )
    model = TransformerClassifier(vocab_size, config, pad_idx=pad_idx).to(device)
    optimizer = optim.Adam(model.parameters(), lr=config["lr"])
    criterion = nn.CrossEntropyLoss()

    norm_name = "dyt" if config["use_dyt"] else "layernorm"
    os.makedirs("results", exist_ok=True)
    log_path = os.path.join("results", f"{norm_name}_seed{args.seed}.csv")
    with open(log_path, "w", newline="", encoding="utf-8") as log_file:
        writer = csv.writer(log_file)
        writer.writerow(["epoch", "train_loss", "train_acc", "val_loss", "val_acc", "test_loss", "test_acc"])

        for epoch in range(config["epochs"]):
            train_loss, train_acc = train(model, train_loader, optimizer, criterion, device)
            val_loss, val_acc = evaluate(model, val_loader, criterion, device)
            print(f"Epoch {epoch+1}/{config['epochs']} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")
            writer.writerow(
                [epoch + 1, f"{train_loss:.6f}", f"{train_acc:.4f}", f"{val_loss:.6f}", f"{val_acc:.4f}", "", ""]
            )

    # The official test set is evaluated exactly once, after training is complete.
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    print(f"Test Acc (evaluated once): {test_acc:.4f} | Test Loss: {test_loss:.4f}")
    with open(log_path, "a", newline="", encoding="utf-8") as log_file:
        csv.writer(log_file).writerow(["test", "", "", "", "", f"{test_loss:.6f}", f"{test_acc:.4f}"])


if __name__ == "__main__":
    args = parse_args()
    run(resolve_config(config, args), args)
