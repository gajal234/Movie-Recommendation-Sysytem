import pandas as pd
import random
from sklearn.preprocessing import MinMaxScaler,OneHotEncoder
from sklearn.cluster import DBSCAN
from sklearn.metrics import silhouette_score

df_amazon = pd.read_csv("C:\\Users\\acer\\Downloads\\credits_5000_clean.csv")
df_hbo = pd.read_csv("C:\\Users\\acer\\Downloads\\titles_5000_clean.csv")
df_netflix = pd.read_csv("C:\\Users\\acer\\Downloads\\synthetic_5000_like_uploaded.csv")
# print(df.columns.tolist())
df_movies = pd.concat([df_amazon,df_hbo,df_netflix],axis=1)
df_movies.drop(["name","description","age_certification","character","person_id","role"],axis=1,inplace=True)
df_movies = df_movies.loc[:, ~df_movies.columns.duplicated()]
df_movies["production_countries"] = (
    df_movies["production_countries"]
    .str.replace(r"\[", "", regex=True)
    .str.replace(r"'", "", regex=True)
    .str.replace(r"\]", "", regex=True)
)
df_movies["lead_prod_county"] = df_movies["production_countries"].str.split(",").str[0]
df_movies["lead_prod_county"] = df_movies["lead_prod_county"].str.strip()
df_movies["count_prod_count"] = df_movies["production_countries"].str.split(",").str.len()
# print(df_movies["count_prod_count"])

df_movies["genres"] = (
    df_movies["genres"]
    .str.replace(r"\[","",regex=True)
    .str.replace(r"'","",regex=True)
    .str.replace(r"\]","",regex=True)
)
df_movies["main_genre"] = df_movies["genres"].str.split(",").str[0]
df_movies["main_genre"] = df_movies["main_genre"].str.strip()
df_movies.drop(["production_countries","genres","id","imdb_id"],axis=1,inplace=True,errors="ignore")
df_movies.set_index("title",inplace=True)

from sklearn.preprocessing import OneHotEncoder

# One-hot encode categorical columns
ohe = OneHotEncoder(dtype=int, drop="first", sparse_output=False)
encoded_array = ohe.fit_transform(df_movies[["type","lead_prod_county","main_genre"]])

# Create DataFrame with column names
encoded_df = pd.DataFrame(encoded_array, 
                          columns=ohe.get_feature_names_out(["type","lead_prod_county","main_genre"]),
                          index=df_movies.index)

# Concatenate with original numeric columns
df_dummy = pd.concat([df_movies.drop(["type","lead_prod_county","main_genre"], axis=1), encoded_df], axis=1)

# print(df_dummy.head())


scalar = MinMaxScaler()
numeric_cols = df_dummy.select_dtypes(include="number").columns.difference(encoded_df.columns)
df_scaled_num = scalar.fit_transform(df_dummy[numeric_cols])
df_scaled_num = pd.DataFrame(df_scaled_num, columns=numeric_cols, index=df_dummy.index)

# combine scaled numeric + unscaled dummy
df_scaled = pd.concat([df_scaled_num, encoded_df], axis=1)


# print(df_movies.columns.tolist())

epi_sample = [0.2,0.5,1]
min_sample = [5,10,30]

# for eps in epi_sample:
#     for min in min_sample:
#         cluster = DBSCAN(epi_sample=eps,min_samples=min).fit(df_scaled)
#         cluster_label = cluster.labels_
#         if len(set(cluster.labels_)) ==1 :
#             continue
#         sill_score = silhouette_score(df_scaled,cluster_label)

#         print("eps : ",eps ,
#               ", min_sample : ",min ,
#               ", no of cluster : ",len(set(cluster_label)),
#               ", sill_score : ",sill_score 
#               )
        
dbscan_model = DBSCAN(eps=0.5,min_samples=5).fit(df_scaled)
# print("for eps =", 0.5 ,
#       "for min sample =", 5 ,
#       "no. of cluster =", len(set(dbscan_model.labels_)) ,
#       "sell_score =", silhouette_score(df_scaled,dbscan_model.labels_))

df_movies["dbscan_cluster"] = dbscan_model.labels_
# print(df_movies["dbscan_cluster"])

def recommend_movie(movie_name : str):
    movie_name = movie_name.lower()
    df_movies["name"] = df_movies.index.str.lower()

    movie = df_movies[df_movies["name"].str.contains(movie_name,na=False)]

    if not movie.empty:
        cluster = movie["dbscan_cluster"].values[0]
        cluster_movie = df_movies[df_movies["dbscan_cluster"]==cluster]

        if len(cluster_movie)>=5:
            recommended_movies = random.sample(list(cluster_movie.index),5)
        else:
            recommended_movies = list(cluster_movie.index)
        print("recommended movies are ---")
        for m in recommended_movies:
            print(m)


    else:
        print("Movie not found in the dataset")
 
movie = input("enter movie name --")
print("\n")
recommend_movie(movie)

df_movies.to_csv("Day10_clustering\models\cluster_movies.csv",index=False)

