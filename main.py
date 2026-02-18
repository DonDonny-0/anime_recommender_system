import joblib
import streamlit as st
import pandas as pd
from surprise.model_selection import KFold, train_test_split
from collaborative import get_top_n_recommendations
from surprise import Dataset, Reader
from contentBased import get_recommendations, get_k_recommendations


anime = pd.read_csv('data/cleaned-anime-dataset.csv')
ratings = pd.read_csv('data/cleaned-ratings-dataset.csv')
anime_titles = anime['Name'].values

user_ids = ratings['user_id'].unique()

reader = Reader(rating_scale=(ratings['rating'].min(), ratings['rating'].max()))
data = Dataset.load_from_df(ratings[['user_id', 'anime_id', 'rating']], reader)

train_set = data.build_full_trainset()

kf = KFold(n_splits=3)

model = joblib.load('SVDModel.pkl')

all_anime_ids = anime['anime_id'].tolist()

st.header("Anime Recommender System")
get_title = st.selectbox("Recommend by title", anime_titles)

if st.button("Get Title Recommendations"):

    recommendations = get_recommendations(get_title)
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.text(recommendations[0])
    with col2:
        st.text(recommendations[1])
    with col3:
        st.text(recommendations[2])
    with col4:
        st.text(recommendations[3])
    with col5:
        st.text(recommendations[4])
    col6, col7, col8, col9, col10 = st.columns(5)
    with col6:
        st.text(recommendations[5])
    with col7:
        st.text(recommendations[6])
    with col8:
        st.text(recommendations[7])
    with col9:
        st.text(recommendations[8])
    with col10:
        st.text(recommendations[9])


get_user = st.selectbox("recommend by user (CBF)", user_ids)

if st.button("Get CBF Recommendations"):

    recommendations = get_k_recommendations(get_user)
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.text(recommendations[0])
    with col2:
        st.text(recommendations[1])
    with col3:
        st.text(recommendations[2])
    with col4:
        st.text(recommendations[3])
    with col5:
        st.text(recommendations[4])
    col6, col7, col8, col9, col10 = st.columns(5)
    with col6:
        st.text(recommendations[5])
    with col7:
        st.text(recommendations[6])
    with col8:
        st.text(recommendations[7])
    with col9:
        st.text(recommendations[8])
    with col10:
        st.text(recommendations[9])


get_user2 = st.selectbox("Recommend by user (CF)", user_ids)

if st.button("Get CF Recommendations"):
    recommendations = get_top_n_recommendations(model, train_set, get_user2)
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.text(recommendations[0])
    with col2:
        st.text(recommendations[1])
    with col3:
        st.text(recommendations[2])
    with col4:
        st.text(recommendations[3])
    with col5:
        st.text(recommendations[4])
    col6, col7, col8, col9, col10 = st.columns(5)
    with col6:
        st.text(recommendations[5])
    with col7:
        st.text(recommendations[6])
    with col8:
        st.text(recommendations[7])
    with col9:
        st.text(recommendations[8])
    with col10:
        st.text(recommendations[9])


