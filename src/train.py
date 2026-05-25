import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.dataset import MovieSequenceDataset, collate_fn, load_data, process_data
from src.model import SequenceRecommender


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CACHE_FILE = PROJECT_ROOT / "artifacts" / "models" / "sequence_model_ml1m.pt"

def train_with_oom_fallback(create_model_fn, train_dataset, val_dataset, 
                            optimizer_name='adam', lr=1e-3, num_epochs=10, 
                            device='cuda', start_batch_size=256):
    """
    Trains the SequenceRecommender model with automatic OOM recovery by halving batch size.
    """
    batch_size = start_batch_size
    
    while batch_size >= 16:
        print(f"Starting training with batch_size={batch_size}, optimizer={optimizer_name}, lr={lr}")
        try:
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
            
            model = create_model_fn().to(device)
            # Use CrossEntropyLoss directly on raw logits (per requirements)
            criterion = nn.CrossEntropyLoss()
            
            if optimizer_name.lower() == 'adam':
                optimizer = torch.optim.Adam(model.parameters(), lr=lr)
            elif optimizer_name.lower() == 'sgd':
                optimizer = torch.optim.SGD(model.parameters(), lr=lr)
            else:
                raise ValueError("optimizer_name must be 'adam' or 'sgd'")
            
            train_losses, val_losses = [], []
            
            for epoch in range(num_epochs):
                model.train()
                epoch_loss = 0.0
                
                for user_ids, padded_seqs, seq_lengths, targets in train_loader:
                    user_ids = user_ids.to(device)
                    padded_seqs = padded_seqs.to(device)
                    targets = targets.to(device)
                    
                    optimizer.zero_grad()
                    logits = model(user_ids, padded_seqs, seq_lengths)
                    loss = criterion(logits, targets)
                    loss.backward()
                    optimizer.step()
                    
                    epoch_loss += loss.item()
                    
                avg_train = epoch_loss / len(train_loader)
                
                # Validation loop
                model.eval()
                val_loss = 0.0
                with torch.no_grad():
                    for user_ids, padded_seqs, seq_lengths, targets in val_loader:
                        user_ids = user_ids.to(device)
                        padded_seqs = padded_seqs.to(device)
                        targets = targets.to(device)
                        
                        logits = model(user_ids, padded_seqs, seq_lengths)
                        loss = criterion(logits, targets)
                        val_loss += loss.item()
                        
                avg_val = val_loss / len(val_loader)
                
                train_losses.append(avg_train)
                val_losses.append(avg_val)
                print(f"Epoch [{epoch+1}/{num_epochs}] Train Loss: {avg_train:.4f} | Val Loss: {avg_val:.4f}")
                
            return model, train_losses, val_losses, batch_size
            
        except RuntimeError as e:
            if 'out of memory' in str(e).lower() or 'oom' in str(e).lower():
                torch.cuda.empty_cache()
                print(f"CUDA OOM detected at batch_size={batch_size}. Halving batch size...")
                batch_size //= 2
            else:
                raise e
                
    raise RuntimeError("Failed to train without OOM even at minimum batch size.")


def evaluate_model(model, test_loader, device='cuda'):
    """
    Evaluates the trained SequenceRecommender on Test split interactions to compute:
    - Top-1 Accuracy
    - Hit Ratio @ 10
    """
    model.eval()

    top1_correct = 0
    hr10_hits = 0
    total = 0

    with torch.no_grad():
        for user_ids, padded_seqs, seq_lengths, targets in test_loader:
            user_ids = user_ids.to(device)
            padded_seqs = padded_seqs.to(device)
            targets = targets.to(device)

            # Application of Softmax dimension matching inside predict()
            probs = model.predict(user_ids, padded_seqs, seq_lengths)

            # 1. Top-1 Accuracy: does the argmax match the target?
            top1_preds = probs.argmax(dim=-1)
            top1_correct += (top1_preds == targets).sum().item()

            # 2. Hit Ratio @ 10: does the target exist in the top 10 probabilities?
            top10_preds = torch.topk(probs, k=10, dim=-1).indices

            # Expand target to match Top-K tensor shape for membership check
            targets_expanded = targets.unsqueeze(1).expand_as(top10_preds)
            hits = (top10_preds == targets_expanded).sum().item()
            hr10_hits += hits

            total += targets.size(0)

    top1_acc = top1_correct / total if total > 0 else 0
    hr10 = hr10_hits / total if total > 0 else 0

    return top1_acc, hr10


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def build_data(max_seq_len: int):
    ratings_df, _ = load_data("data", dataset="ml-1m")
    train_data, val_data, test_data, movie2idx, user2idx = process_data(ratings_df, max_seq_len=max_seq_len)
    train_dataset = MovieSequenceDataset(train_data)
    val_dataset = MovieSequenceDataset(val_data)
    test_dataset = MovieSequenceDataset(test_data)
    test_loader = DataLoader(test_dataset, batch_size=256, shuffle=False, collate_fn=collate_fn)
    num_users = len(user2idx)
    num_movies = len(movie2idx) + 1
    return train_dataset, val_dataset, test_loader, num_users, num_movies


def make_model_fn(num_users: int, num_movies: int, rnn_type: str):
    def _create():
        return SequenceRecommender(num_users=num_users, num_movies=num_movies, rnn_type=rnn_type)

    return _create


def run_training(
    force: bool = False,
    seed: int = 42,
    epochs: int = 10,
    max_seq_len: int = 50,
    rnn_type: str = "gru",
    optimizer_name: str = "adam",
    lr: float = 1e-3,
):
    CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)

    if CACHE_FILE.exists() and not force:
        print(f"Cache exists, skipping training: {CACHE_FILE}")
        return

    set_seed(seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    train_dataset, val_dataset, test_loader, num_users, num_movies = build_data(max_seq_len=max_seq_len)

    print(
        f"Training ML-1M with rnn_type={rnn_type}, optimizer={optimizer_name}, lr={lr}, epochs={epochs}, seed={seed}"
    )
    model, train_losses, val_losses, final_batch_size = train_with_oom_fallback(
        make_model_fn(num_users, num_movies, rnn_type),
        train_dataset,
        val_dataset,
        optimizer_name=optimizer_name,
        lr=lr,
        num_epochs=epochs,
        device=device,
        start_batch_size=256,
    )
    top1, hr10 = evaluate_model(model, test_loader, device=device)

    cache = {
        "model": model.to("cpu"),
        "metrics": {"top1": float(top1), "hr10": float(hr10)},
        "config": {
            "dataset": "ml-1m",
            "rnn_type": rnn_type,
            "optimizer": optimizer_name,
            "lr": lr,
            "epochs": epochs,
            "max_seq_len": max_seq_len,
            "seed": seed,
            "batch_size": final_batch_size,
        },
        "train_losses": train_losses,
        "val_losses": val_losses,
    }

    torch.save(cache, CACHE_FILE)
    print(f"Saved: {CACHE_FILE}")
    print(f"Top1={top1:.4f}, HR10={hr10:.4f}")


def parse_args():
    parser = argparse.ArgumentParser(description="Train ML-1M sequence recommender cache.")
    parser.add_argument("--force", action="store_true", help="Retrain even if cache already exists.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max-seq-len", type=int, default=50)
    parser.add_argument("--rnn-type", choices=["rnn", "lstm", "gru"], default="gru")
    parser.add_argument("--optimizer", choices=["adam", "sgd"], default="adam")
    parser.add_argument("--lr", type=float, default=1e-3)
    return parser.parse_args()


def main():
    args = parse_args()
    run_training(
        force=args.force,
        seed=args.seed,
        epochs=args.epochs,
        max_seq_len=args.max_seq_len,
        rnn_type=args.rnn_type,
        optimizer_name=args.optimizer,
        lr=args.lr,
    )


if __name__ == "__main__":
    main()
