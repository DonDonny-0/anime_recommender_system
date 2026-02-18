from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import linear_kernel, cosine_similarity
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import hstack
from collections import Counter

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sb

import warnings
warnings.filterwarnings('ignore')

anime_df = pd.read_csv('data/cleaned-anime-dataset.csv')
ratings_df = pd.read_csv('data/cleaned-ratings-dataset.csv')

tfidf = TfidfVectorizer(stop_words='english')
tfidf_matrix = tfidf.fit_transform(anime_df['Synopsis'])

count = CountVectorizer(tokenizer=lambda x: x.split(', '))
genre_matrix = count.fit_transform(anime_df['Genres'])

normalized_genre_matrix = normalize(genre_matrix, norm='l2')

combined_matrix = hstack([tfidf_matrix, genre_matrix])

def get_list(x):
    if isinstance(x, str):
        return x.split(", ")
    return []


def clean_data(x):
    if isinstance(x, list):
        return [str.lower(i.replace(" ", "")) for i in x]
    else:
        if isinstance(x, str):
            return str.lower(x.replace(" ", ""))


def create_soup(x):
    return ' '.join(x['Genres']) + ' ' + ' '.join(x['Type']) + ' ' + ' '.join(x['Licensors']) \
        + ' ' + ' '.join(x['Studios']) + ' ' + ' '.join(x['Producers'])


features = ['Genres', 'Type', 'Licensors', 'Producers', 'Studios']

for feature in features:
    anime_df[feature] = anime_df[feature].apply(get_list)


for feature in features:
    anime_df[feature] = anime_df[feature].apply(clean_data)


# count_soup = CountVectorizer(stop_words='english')
# soup_matrix = count_soup.fit_transform(anime_df['soup'])


cosine_sim1 = cosine_similarity(tfidf_matrix, tfidf_matrix)
cosine_sim2 = cosine_similarity(genre_matrix, genre_matrix)
cosine_sim3 = cosine_similarity(combined_matrix, combined_matrix)
# cosine_sim4 = cosine_similarity(soup_matrix, soup_matrix)

knn = NearestNeighbors(metric='cosine', algorithm='brute')
knn.fit(combined_matrix)


def get_recommendations(title, cosine_sim=cosine_sim2):
    if title not in anime_df['Name'].values:
        return f"{title} not found"

    idx = anime_df[anime_df['Name'] == title].index[0]

    sim_scores = list(enumerate(cosine_sim[idx]))
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    recommendations = []

    for i in sim_scores[1:11]:
        recommendations.append(anime_df.iloc[i[0]].Name)
    return recommendations


def get_k_recommendations(user_idx):
    user_ratings_df = ratings_df[ratings_df['user_id'] == user_idx]

    # Get the top-rated anime by the user
    top_rated_ids = user_ratings_df.sort_values(by='rating', ascending=False)['anime_id'].values
    top_k_recommendations = pd.DataFrame()

    # For each top-rated anime, find similar ones
    for anime_id in top_rated_ids:
        idx = anime_df[anime_df['anime_id'] == anime_id].index[0]
        distances, indices = knn.kneighbors(combined_matrix[idx], n_neighbors=4)  # 1 self + 3 neighbors

        similar_anime = anime_df.iloc[indices[0]]
        similar_anime['Similarity'] = 1 - distances[0]

        top_k_recommendations = pd.concat([top_k_recommendations, similar_anime])

    # Remove anime the user already rated
    top_k_recommendations = top_k_recommendations[~top_k_recommendations['anime_id'].isin(user_ratings_df['anime_id'])]

    # Drop duplicates and sort by similarity
    top_k_recommendations = top_k_recommendations.drop_duplicates('anime_id')
    top_k_recommendations = top_k_recommendations.sort_values(by='Similarity', ascending=False)

    return top_k_recommendations['Name'][:10].tolist()


print(get_k_recommendations(1407))





