import pandas as pd
import streamlit as st
import random

# Load data
df_movies = pd.read_csv("Day10_clustering/models/cluster_movies.csv")

# Ensure movie names are in lowercase for matching
df_movies["name"] = df_movies["name"].str.lower()

def recommend_movie(movie_name: str):
    movie_name = movie_name.lower()

    # Find matching movie
    movie = df_movies[df_movies["name"].str.contains(movie_name, na=False)]

    if not movie.empty:
        cluster = movie["dbscan_cluster"].values[0]
        cluster_movie = df_movies[df_movies["dbscan_cluster"] == cluster]

        if len(cluster_movie) >= 5:
            recommended_movies = random.sample(list(cluster_movie["name"]), 5)
        else:
            recommended_movies = list(cluster_movie["name"])
        
        return recommended_movies
    else:
        return []
    

# Streamlit UI
st.title("🎬 Movie Recommendation System (DBSCAN)")
st.write("---------------------------------------------")
st.subheader("Supporting datasets are:")
st.write("- Netflix Movie & TV shows")
st.write("- HBO Movie & TV shows")
st.write("- Amazon Prime Movie & TV shows")
st.write("----------------------------------------------")

# Dropdown with proper case
movie_names = df_movies["name"].str.title().values   # nicer look
movie_name = st.selectbox("Search for a movie", options=movie_names)

if st.button("Recommend"):
    recommendations = recommend_movie(movie_name)
    if recommendations:
        st.write("We recommend you these movies:")
        st.table(recommendations)
    else:
        st.error("Movie not found in the dataset.")
