import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# -------------------------------
# LOAD DATA
# -------------------------------
@st.cache_data
def load_data(file_path):
    df = pd.read_csv(file_path)
    df.drop_duplicates(inplace=True)
    df['Movie_Storyline_Combined'] = df['Movie Title'] + " " + df['Storyline']
    return df

# -------------------------------
# TF-IDF VECTOR
# -------------------------------
@st.cache_data
def create_tfidf_matrix(df):
    tfidf = TfidfVectorizer(
        stop_words='english',
        max_features=1500,
        ngram_range=(1,2)
    )
    tfidf_matrix = tfidf.fit_transform(df['Movie_Storyline_Combined'])
    return tfidf, tfidf_matrix

# -------------------------------
# RECOMMENDATION FUNCTION
# -------------------------------
def search_movie(query, df, tfidf_obj, tfidf_matrix):
    query_vec = tfidf_obj.transform([query.lower()])
    similarity = cosine_similarity(query_vec, tfidf_matrix).flatten()

    top_indices = similarity.argsort()[-5:][::-1]  
    return df.iloc[top_indices][['Movie Title', 'Storyline']]

# -------------------------------
# STREAMLIT UI
# -------------------------------
st.set_page_config(page_title="IMDb Movie Recommender",layout="wide")

def set_background():
    st.markdown(
        """
        <style>
        .stApp {
            background-image: url("https://images.unsplash.com/photo-1517604931442-7e0c8ed2963c");
            background-size: cover;
            background-position: center;
            background-attachment: fixed;
        }

        /* Faded theatre background */
        .stApp::before {
            content: "";
            position: fixed;
            top: 0;
            left: 0;
            width: 100%;
            height: 100%;
            backdrop-filter: blur(8px);
            background: rgba(0, 0, 0, 0.75);
            z-index: -1;
        }

        /* White text */
        h1, h2, h3, h4, h5, h6,
        p, div, span, label {
            color: white !important;
        }

        /* Black input box */
        .stTextInput > div > div > input {
            background-color: black !important;
            color: white !important;
            border-radius: 8px;
            border: 1px solid white;
        }

        </style>
        """,
        unsafe_allow_html=True
    )

set_background()

st.title("IMDb 2024 MOVIE RECOMMENDER")

df = load_data("imdb_movies.csv")
tfidf_obj, tfidf_matrix = create_tfidf_matrix(df)

query = st.text_input("Enter a Movie name or storyline:")

if query:
    with st.spinner("Finding best matches..."):
        results = search_movie(query, df, tfidf_obj, tfidf_matrix)

    st.subheader("Top 5 Recommendations")

    for idx, row in results.iterrows():
        st.markdown(f"### {row['Movie Title']}")
        st.write(row['Storyline'])
        st.markdown("---")

else:
    st.info("Type a movie name or keyword to get recommendations")
