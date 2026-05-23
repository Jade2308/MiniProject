import os
import pandas as pd
import numpy as np


def load_ml1m(data_dir=None):
    if data_dir is None:
        data_dir = os.path.join('data', 'ml-1m')
    movies_path = os.path.join(data_dir, 'movies.dat')
    ratings_path = os.path.join(data_dir, 'ratings.dat')

    movies = pd.read_csv(movies_path, sep='::', engine='python', header=None, names=['MovieID', 'Title', 'Genres'], encoding='latin-1')
    ratings = pd.read_csv(ratings_path, sep='::', engine='python', header=None, names=['UserID', 'MovieID', 'Rating', 'Timestamp'], encoding='latin-1')
    return movies, ratings


def build_genre_similarity(movies_df):
    # Use pandas to build one-hot genre matrix and numpy for cosine similarity
    genre_df = movies_df['Genres'].str.get_dummies(sep='|')
    genre_mat = genre_df.values.astype(float)
    norms = np.linalg.norm(genre_mat, axis=1)
    norms[norms == 0] = 1.0
    normalized = genre_mat / norms[:, None]
    sim = normalized.dot(normalized.T)
    id_to_idx = {int(mid): idx for idx, mid in enumerate(movies_df['MovieID'].astype(int).tolist())}
    return sim, id_to_idx


def recommend_similar(movie_id, movies_df, sim, id_to_idx, top_n=10):
    if int(movie_id) not in id_to_idx:
        return pd.DataFrame()
    idx = id_to_idx[int(movie_id)]
    scores = list(enumerate(sim[idx]))
    scores = sorted(scores, key=lambda x: x[1], reverse=True)
    results = []
    for i, score in scores[1: top_n+1]:
        results.append({'MovieID': int(movies_df.iloc[i]['MovieID']), 'Title': movies_df.iloc[i]['Title'], 'Genres': movies_df.iloc[i]['Genres'], 'Score': float(score)})
    return pd.DataFrame(results)


def recommend_for_user(user_id, ratings_df, movies_df, sim, id_to_idx, top_n=10):
    user_r = ratings_df[ratings_df['UserID'] == int(user_id)]
    if user_r.empty:
        # fallback: top rated movies overall
        avg = ratings_df.groupby('MovieID')['Rating'].mean().reset_index().merge(movies_df, on='MovieID')
        return avg.sort_values('Rating', ascending=False)[['MovieID', 'Title', 'Genres', 'Rating']].head(top_n)

    liked = user_r[user_r['Rating'] >= 4]
    scores = None
    for _, row in liked.iterrows():
        mid = int(row['MovieID'])
        if mid not in id_to_idx:
            continue
        idx = id_to_idx[mid]
        vec = sim[idx]
        weight = float(row['Rating']) - 3.0
        if scores is None:
            scores = weight * vec
        else:
            scores = scores + weight * vec

    if scores is None:
        return pd.DataFrame()

    scored_idx = list(enumerate(scores))
    scored_idx = sorted(scored_idx, key=lambda x: x[1], reverse=True)
    seen = set(user_r['MovieID'].astype(int).tolist())
    results = []
    for i, sc in scored_idx:
        mid = int(movies_df.iloc[i]['MovieID'])
        if mid in seen:
            continue
        results.append({'MovieID': mid, 'Title': movies_df.iloc[i]['Title'], 'Genres': movies_df.iloc[i]['Genres'], 'Score': float(sc)})
        if len(results) >= top_n:
            break
    return pd.DataFrame(results)


if __name__ == '__main__':
    m, r = load_ml1m()
    sim, id_to_idx = build_genre_similarity(m)
    print('Loaded', len(m), 'movies')
