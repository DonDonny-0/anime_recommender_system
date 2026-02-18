import joblib
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.cluster import KMeans
from sklearn.neighbors import NearestNeighbors

from surprise import SVD, KNNBasic, KNNWithMeans, KNNWithZScore, KNNBaseline, NormalPredictor
from surprise.model_selection import cross_validate
from surprise.model_selection import KFold
from surprise import Dataset, Reader
from surprise import accuracy

anime = pd.read_csv('data/cleaned-anime-dataset.csv')
ratings = pd.read_csv('data/cleaned-ratings-dataset.csv')

reader = Reader(rating_scale=(ratings['rating'].min(), ratings['rating'].max()))
data = Dataset.load_from_df(ratings[['user_id', 'anime_id', 'rating']], reader)

train_set = data.build_full_trainset()

model = joblib.load('SVDModel.pkl')


def get_top_n_recommendations(model, trainset, user_id, n=10):
    # Get list of all items
    all_items = trainset.all_items()
    item_inner_ids = list(all_items)
    item_raw_ids = [trainset.to_raw_iid(iid) for iid in item_inner_ids]

    # Get items the user has already rated
    user_inner_id = trainset.to_inner_uid(user_id)
    rated_items = set([j for (j, _) in trainset.ur[user_inner_id]])

    # Filter unseen items
    unseen_items = [iid for iid in item_inner_ids if iid not in rated_items]

    # Predict scores for unseen items
    predictions = [model.predict(user_id, trainset.to_raw_iid(iid)) for iid in unseen_items]

    # Sort by estimated rating
    predictions.sort(key=lambda x: x.est, reverse=True)

    # Return top N
    # return [(pred.iid, pred.est) for pred in predictions[:n]]
    top_n = predictions[:n]
    result = []
    for pred in top_n:
        anime_name = anime.loc[anime['anime_id'] == int(pred.iid), 'Name'].values
        anime_name = anime_name[0] if len(anime_name) > 0 else f"(Unknown ID: {pred.iid})"
        result.append(anime_name)

    return result


recommendations = get_top_n_recommendations(model, train_set, user_id=1407, n=10)
print("Top 10 Recommended Anime for User 1407:\n")
for anime_name in recommendations:
    print(f"Anime: {anime_name}")
