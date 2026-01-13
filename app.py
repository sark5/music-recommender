import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics.pairwise import cosine_similarity

@st.cache_data
def load_data():
    return pd.read_csv("spotify_tracks.csv")

df = load_data()

feature_cols = [
    "danceability", "energy", "loudness",
    "speechiness", "acousticness",
    "instrumentalness", "liveness",
    "valence", "tempo"
]

df = df.dropna(subset=feature_cols)

scaler = StandardScaler()
scaled_features = scaler.fit_transform(df[feature_cols])

def recommend_tracks(track_index, n=5):
    target = scaled_features[track_index].reshape(1, -1)

    similarity = cosine_similarity(target, scaled_features).flatten()

    top_indices = np.argsort(similarity)[::-1][1:n+1]

    return df.iloc[top_indices][[
        "track_name", "artists",
        "album_name", "track_genre", "popularity"
    ]]

st.title("🎧 Spotify-Style Music Recommendation System")

track_name = st.selectbox("Choose a track", df["track_name"])

track_index = df[df["track_name"] == track_name].index[0]

if st.button("Recommend"):
    recs = recommend_tracks(track_index)

    for _, row in recs.iterrows():
        st.markdown(
            f"""
            **🎵 {row['track_name']}**  
            Artist: *{row['artists']}*  
            Genre: `{row['track_genre']}`  
            Popularity: {row['popularity']}
            """
        )
