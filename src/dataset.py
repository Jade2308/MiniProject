import os
import urllib.request
import zipfile
import pandas as pd
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence

def _detect_movielens_dataset(data_dir):
    ml25_path = os.path.join(data_dir, 'ml-25m')
    ml1m_path = os.path.join(data_dir, 'ml-1m')
    ml100k_path = os.path.join(data_dir, 'ml-100k')

    if os.path.exists(os.path.join(ml25_path, 'ratings.csv')) and os.path.exists(os.path.join(ml25_path, 'movies.csv')):
        return 'ml-25m', ml25_path

    if os.path.exists(os.path.join(ml100k_path, 'ratings.csv')) and os.path.exists(os.path.join(ml100k_path, 'movies.csv')):
        return 'ml-100k', ml100k_path

    if os.path.exists(os.path.join(ml1m_path, 'ratings.dat')) and os.path.exists(os.path.join(ml1m_path, 'movies.dat')):
        return 'ml-1m', ml1m_path

    return None, None

def _resolve_dataset_path(data_dir, dataset):
    dataset = (dataset or 'ml-1m').lower()

    if dataset == 'ml-1m':
        direct_path = data_dir
        nested_path = os.path.join(data_dir, 'ml-1m')

        if os.path.exists(os.path.join(direct_path, 'ratings.dat')) and os.path.exists(os.path.join(direct_path, 'movies.dat')):
            return direct_path
        if os.path.exists(os.path.join(nested_path, 'ratings.dat')) and os.path.exists(os.path.join(nested_path, 'movies.dat')):
            return nested_path

    if dataset == 'ml-25m':
        direct_path = data_dir
        nested_path = os.path.join(data_dir, 'ml-25m')

        if os.path.exists(os.path.join(direct_path, 'ratings.csv')) and os.path.exists(os.path.join(direct_path, 'movies.csv')):
            return direct_path
        if os.path.exists(os.path.join(nested_path, 'ratings.csv')) and os.path.exists(os.path.join(nested_path, 'movies.csv')):
            return nested_path

    if dataset == 'ml-100k':
        direct_path = data_dir
        nested_path = os.path.join(data_dir, 'ml-100k')
        legacy_path = os.path.join(data_dir, 'ml-latest-small')

        if os.path.exists(os.path.join(direct_path, 'ratings.csv')) and os.path.exists(os.path.join(direct_path, 'movies.csv')):
            return direct_path
        if os.path.exists(os.path.join(nested_path, 'ratings.csv')) and os.path.exists(os.path.join(nested_path, 'movies.csv')):
            return nested_path
        if os.path.exists(os.path.join(legacy_path, 'ratings.csv')) and os.path.exists(os.path.join(legacy_path, 'movies.csv')):
            return legacy_path

    return None

def download_and_extract_movielens(data_dir='data', dataset='ml-1m'):
    if not os.path.exists(data_dir):
        os.makedirs(data_dir)
        
    dataset = (dataset or 'ml-1m').lower()
    if dataset in ('ml-100k', 'ml-latest-small', 'latest-small', '100k'):
        dataset = 'ml-100k'

    if dataset not in ('ml-1m', 'ml-25m', 'ml-100k'):
        raise ValueError("dataset must be 'ml-1m', 'ml-25m', or 'ml-100k'")

    if dataset == 'ml-100k':
        zip_name = 'ml-latest-small.zip'
        extract_name = 'ml-latest-small'
    else:
        zip_name = f'{dataset}.zip'
        extract_name = dataset

    zip_path = os.path.join(data_dir, zip_name)
    extract_path = os.path.join(data_dir, extract_name)
    
    if not os.path.exists(extract_path):
        url = f'https://files.grouplens.org/datasets/movielens/{zip_name}'
        print(f"Downloading Movielens {dataset.upper()} from {url}...")
        urllib.request.urlretrieve(url, zip_path)
        print("Extracting...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(data_dir)
        print("Extraction complete.")
    
    return extract_path

def load_data(data_dir='data', dataset='ml-1m'):
    dataset = (dataset or 'ml-1m').lower()

    if dataset in ('ml-100k', 'ml-latest-small', 'latest-small', '100k'):
        dataset = 'ml-100k'

    resolved_path = _resolve_dataset_path(data_dir, dataset)

    if dataset == 'auto':
        detected_dataset, extract_path = _detect_movielens_dataset(data_dir)
        if detected_dataset is None:
            raise FileNotFoundError(
                f"No MovieLens dataset found in {data_dir}. Expected either data/ml-1m/, data/ml-25m/, or data/ml-100k/."
            )
        dataset = detected_dataset
        resolved_path = _resolve_dataset_path(data_dir, dataset)
    else:
        if resolved_path is None:
            extract_path = download_and_extract_movielens(data_dir, dataset=dataset)
            resolved_path = _resolve_dataset_path(extract_path, dataset)

    if resolved_path is None:
        raise FileNotFoundError(
            f"Could not find expected files for {dataset} in {data_dir}."
        )
    extract_path = resolved_path

    if dataset == 'ml-1m':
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
    elif dataset == 'ml-100k':
        ratings_file = os.path.join(extract_path, 'ratings.csv')
        movies_file = os.path.join(extract_path, 'movies.csv')

        ratings_df = pd.read_csv(ratings_file)
        if 'userId' in ratings_df.columns and 'movieId' in ratings_df.columns:
            ratings_df = ratings_df.rename(columns={'userId': 'user_id', 'movieId': 'movie_id'})
        elif 'user_id' not in ratings_df.columns or 'movie_id' not in ratings_df.columns:
            raise ValueError('ratings.csv for ml-100k must include userId/movieId or user_id/movie_id columns')

        if 'rating' not in ratings_df.columns:
            ratings_df['rating'] = np.nan

        movies_df = pd.read_csv(movies_file)
        if 'movieId' in movies_df.columns:
            movies_df = movies_df.rename(columns={'movieId': 'movie_id'})
    elif dataset == 'ml-25m':
        ratings_file = os.path.join(extract_path, 'ratings.csv')
        movies_file = os.path.join(extract_path, 'movies.csv')

        ratings_df = pd.read_csv(
            ratings_file,
            usecols=['userId', 'movieId', 'timestamp']
        ).rename(columns={'userId': 'user_id', 'movieId': 'movie_id'})
        ratings_df['rating'] = np.nan

        movies_df = pd.read_csv(movies_file)
        movies_df = movies_df.rename(columns={'movieId': 'movie_id'})
    else:
        raise ValueError("dataset must be 'ml-1m', 'ml-25m', or 'auto'")

    return ratings_df, movies_df

def process_data(ratings_df, max_seq_len=50, max_users=None):
    """
    Process ratings into train/val/test sequences.
    For large datasets (ML-25M), subsample users to avoid OOM.
    
    Args:
        ratings_df: DataFrame with columns [user_id, movie_id, timestamp]
        max_seq_len: Maximum sequence length (recommend 20 for ML-25M)
        max_users: If set, subsample to this many users (None = use all)
    """
    # Subsample users if dataset is too large
    unique_users = ratings_df['user_id'].unique()
    if max_users is not None and len(unique_users) > max_users:
        print(f"Warning: Subsampling from {len(unique_users)} to {max_users} users to avoid OOM...")
        sampled_users = np.random.choice(unique_users, size=max_users, replace=False)
        ratings_df = ratings_df[ratings_df['user_id'].isin(sampled_users)].copy()
        unique_users = ratings_df['user_id'].unique()
        print(f"Done filtering: {len(unique_users)} users, {len(ratings_df)} ratings")
    
    # Remap movie IDs to 1..M (0 is reserved for padding)
    unique_movies = ratings_df['movie_id'].unique()
    movie2idx = {mid: idx + 1 for idx, mid in enumerate(unique_movies)}
    
    # Remap user IDs to 0..U-1
    user2idx = {uid: idx for idx, uid in enumerate(unique_users)}
    
    ratings_df['movie_idx'] = ratings_df['movie_id'].map(movie2idx)
    ratings_df['user_idx'] = ratings_df['user_id'].map(user2idx)
    
    # Sort strictly chronologically
    ratings_df = ratings_df.sort_values(['user_idx', 'timestamp'])
    
    train_data, val_data, test_data = [], [], []
    
    for user_idx, user_df in ratings_df.groupby('user_idx'):
        movies = user_df['movie_idx'].tolist()
        n_inter = len(movies)
        
        if n_inter < 3: # Handle edge case: need at least 3 for valid split (train, val, test)
            continue
            
        train_end = int(n_inter * 0.8)
        val_end = int(n_inter * 0.9)
        
        train_movies = movies[:train_end]
        val_movies = movies[train_end:val_end]
        test_movies = movies[val_end:]
        
        def get_seqs(interactions):
            seqs, targs = [], []
            for i in range(1, len(interactions)):
                # Truncate to max_seq_len correctly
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
    # Right-padding with 0
    padded_sequences = pad_sequence(sequences, batch_first=True, padding_value=0)
    
    return torch.stack(user_ids), padded_sequences, sequence_lengths, torch.stack(targets)

def get_dataloaders(batch_size=256, max_seq_len=50, data_dir='data', dataset='ml-1m'):
    ratings_df, movies_df = load_data(data_dir=data_dir, dataset=dataset)
    train_data, val_data, test_data, movie2idx, user2idx = process_data(ratings_df, max_seq_len=max_seq_len)
    
    train_dataset = MovieSequenceDataset(train_data)
    val_dataset = MovieSequenceDataset(val_data)
    test_dataset = MovieSequenceDataset(test_data)
    
    # Shuffle only training data
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    
    # Useful artifacts for modeling and demo
    num_users = len(user2idx)
    num_movies = len(movie2idx) + 1 # +1 for padding index 0
    
    return train_loader, val_loader, test_loader, num_users, num_movies, movie2idx, user2idx, movies_df
