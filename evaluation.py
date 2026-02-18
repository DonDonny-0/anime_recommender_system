import pandas as pd

from surprise import SVD, KNNBasic, KNNWithMeans, KNNWithZScore, KNNBaseline, NormalPredictor
from surprise.model_selection import cross_validate
from surprise import Dataset, Reader


ratings = pd.read_csv('data/cleaned-ratings-dataset.csv')

reader = Reader(rating_scale=(ratings['rating'].min(), ratings['rating'].max()))
data = Dataset.load_from_df(ratings[['user_id', 'anime_id', 'rating']], reader)

models = {
    'SVD': SVD(),
    'KNNBasic': KNNBasic(),
    'KNNWithMeans': KNNWithMeans(),
    'KNNWithZScore': KNNWithZScore(),
    'KNNBaseline': KNNBaseline(),
    'NormalPredictor': NormalPredictor(),
}

results = []

for name, model in models.items():
    print(f"\n\nEvaluating {name}...")
    cv_result = cross_validate(model, data, measures=['RMSE', 'MAE'], cv=3, verbose=True)
    avg_rmse = cv_result['test_rmse'].mean()
    avg_mae = cv_result['test_mae'].mean()
    results.append({'Model': name, 'RMSE': avg_rmse, 'MAE': avg_mae})

df_results = pd.DataFrame(results).sort_values(by='RMSE')
print("\n=== Model Performance (Sorted by RMSE) ===")
print(df_results)
