import os
import urllib.request
import zipfile
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

def _resolve_ml1m_path(data_dir):
    direct_path = data_dir
    nested_path = os.path.join(data_dir, 'ml-1m')

    if os.path.exists(os.path.join(direct_path, 'ratings.dat')) and os.path.exists(os.path.join(direct_path, 'movies.dat')):
        return direct_path
    if os.path.exists(os.path.join(nested_path, 'ratings.dat')) and os.path.exists(os.path.join(nested_path, 'movies.dat')):
        return nested_path
    return None


def download_and_extract_movielens(data_dir='data'):
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)

    zip_name = 'ml-1m.zip'
    extract_name = 'ml-1m'

    zip_path = os.path.join(data_dir, zip_name)
    extract_path = os.path.join(data_dir, extract_name)

    if not os.path.exists(extract_path):
        url = f'https://files.grouplens.org/datasets/movielens/{zip_name}'
        print(f"Downloading MovieLens ML-1M from {url}...")
        urllib.request.urlretrieve(url, zip_path)
        print("Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(data_dir)
        print("Extraction complete.")
    
    return _resolve_ml1m_path(data_dir) or extract_path


def load_data(data_dir='data', dataset='ml-1m'):
    dataset = (dataset or 'ml-1m').lower()
    if dataset not in ('ml-1m', 'auto'):
        raise ValueError("Only 'ml-1m' is supported.")

    extract_path = _resolve_ml1m_path(data_dir)
    if extract_path is None:
        extract_path = download_and_extract_movielens(data_dir)
        extract_path = _resolve_ml1m_path(extract_path) or _resolve_ml1m_path(data_dir)

    if extract_path is None:
        raise FileNotFoundError(f"Could not find expected ML-1M files in {data_dir}.")

    ratings_file = os.path.join(extract_path, 'ratings.dat')
    movies_file = os.path.join(extract_path, 'movies.dat')

    ratings_df = pd.read_csv(
        ratings_file,
        sep='::',
        engine='python',
        names=['user_id', 'movie_id', 'rating', 'timestamp'],
        encoding='latin-1'
    )

    movies_df = pd.read_csv(
        movies_file,
        sep='::',
        engine='python',
        names=['movie_id', 'title', 'genres'],
        encoding='latin-1'
    )

    return ratings_df, movies_df


def process_data(ratings_df, max_seq_len=50, max_users=None):
    """
    Process ratings into train/val/test sequences.

    Args:
        ratings_df: DataFrame with columns [user_id, movie_id, timestamp]
        max_seq_len: Maximum sequence length
        max_users: If set, subsample to this many users (None = use all)
    """
    unique_users = ratings_df['user_id'].unique()
    if max_users is not None and len(unique_users) > max_users:
        print(f"Warning: Subsampling from {len(unique_users)} to {max_users} users to avoid OOM...")
        sampled_users = np.random.choice(unique_users, size=max_users, replace=False)
        ratings_df = ratings_df[ratings_df['user_id'].isin(sampled_users)].copy()
        unique_users = ratings_df['user_id'].unique()
        print(f"Done filtering: {len(unique_users)} users, {len(ratings_df)} ratings")
    
    unique_movies = ratings_df['movie_id'].unique()
    movie2idx = {mid: idx + 1 for idx, mid in enumerate(unique_movies)}

    user2idx = {uid: idx for idx, uid in enumerate(unique_users)}

    ratings_df['movie_idx'] = ratings_df['movie_id'].map(movie2idx)
    ratings_df['user_idx'] = ratings_df['user_id'].map(user2idx)

    ratings_df = ratings_df.sort_values(['user_idx', 'timestamp'])

    train_data, val_data, test_data = [], [], []

    for user_idx, user_df in ratings_df.groupby('user_idx'):
        movies = user_df['movie_idx'].tolist()
        n_inter = len(movies)

        if n_inter < 3:
            continue

        train_end = int(n_inter * 0.8)
        val_end = int(n_inter * 0.9)

        train_movies = movies[:train_end]
        val_movies = movies[train_end:val_end]
        test_movies = movies[val_end:]

        def get_seqs(interactions):
            seqs, targs = [], []
            for i in range(1, len(interactions)):
                seq = interactions[max(0, i - max_seq_len):i]
                seqs.append(seq)
                targs.append(interactions[i])
            return seqs, targs

        t_seq, t_targ = get_seqs(train_movies)
        v_seq, v_targ = get_seqs(val_movies)
        te_seq, te_targ = get_seqs(test_movies)

        for s, t in zip(t_seq, t_targ):
            train_data.append((user_idx, s, t))
        for s, t in zip(v_seq, v_targ):
            val_data.append((user_idx, s, t))
        for s, t in zip(te_seq, te_targ):
            test_data.append((user_idx, s, t))

    return train_data, val_data, test_data, movie2idx, user2idx


class MovieSequenceDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        user_idx, seq, target = self.data[idx]
        return (torch.tensor(user_idx, dtype=torch.long),
                torch.tensor(seq, dtype=torch.long),
                torch.tensor(target, dtype=torch.long))


def collate_fn(batch):
    user_ids = [item[0] for item in batch]
    sequences = [item[1] for item in batch]
    targets = [item[2] for item in batch]

    sequence_lengths = torch.tensor([len(s) for s in sequences], dtype=torch.long)
    padded_sequences = pad_sequence(sequences, batch_first=True, padding_value=0)

    return torch.stack(user_ids), padded_sequences, sequence_lengths, torch.stack(targets)


def get_dataloaders(batch_size=256, max_seq_len=50, data_dir='data', dataset='ml-1m'):
    ratings_df, movies_df = load_data(data_dir=data_dir, dataset=dataset)
    train_data, val_data, test_data, movie2idx, user2idx = process_data(ratings_df, max_seq_len=max_seq_len)

    train_dataset = MovieSequenceDataset(train_data)
    val_dataset = MovieSequenceDataset(val_data)
    test_dataset = MovieSequenceDataset(test_data)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)

    num_users = len(user2idx)
    num_movies = len(movie2idx) + 1

    return train_loader, val_loader, test_loader, num_users, num_movies, movie2idx, user2idx, movies_df
