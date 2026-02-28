IMDb Movie Recommendation System Using Storylines
Project Overview
The IMDb Movie Recommendation System Using Storylines is a content-based movie recommender system that suggests movies based on storyline similarity.
This project scrapes 2024 movie data (Movie Name and Storyline) from IMDb using Selenium, processes the text using Natural Language Processing (NLP), and builds a recommendation engine using TF-IDF and Cosine Similarity.
An interactive web application is built using Streamlit, where users can input a movie storyline and receive the Top 5 recommended movies based on similarity.
Domain
Entertainment / Data Analytics / Recommender Systems
Problem Statement
The objective of this project is to:
  Scrape 2024 movie data from IMDb
	Clean and preprocess storyline text using NLP techniques
	Convert text data into numerical vectors using TF-IDF or Count Vectorizer
	Compute Cosine Similarity between storylines
	Recommend the Top 5 most similar movies
	Provide an interactive UI using Streamlit
Business Use Cases
1. Movie Recommendation
Users can input a storyline and receive the top 5 most similar movies.
2. Personalized Entertainment Suggestions
Helps users discover movies based on story preferences.
Skills Gained
	Python, Selenium, Pandas, Streamlit, NLP, TF-IDF, Cosine Similarity,
	Machine Learning, Data Cleaning, Data Analysis, Data Visualization,
	UI Development
Dataset
Data Source  -  IMDb 2024 Movies Page (Scraped using Selenium)
Format	-	CSV File
Tech Stack
Language  -  Python
Libraries & Tools
	Selenium (Web Scraping)
	Pandas (Data Handling)
	Scikit-learn (TF-IDF, Cosine Similarity)
	NLTK / SpaCy (Text Processing)
	Streamlit (Web App)
	Matplotlib / Seaborn (Visualization)
	VS Code (Development Environment)
 Project Workflow
1. Data Scraping
	Use Selenium to extract:
  -->	Movie Name
  -->	Storyline
	Store extracted data in CSV format.
2. Data Preprocessing
	Convert text to lowercase
	Remove stopwords
	Remove punctuation
	Tokenization
	Clean unwanted characters
3. Vectorization
	Apply TF-IDF Vectorizer or Count Vectorizer
	Convert storyline text into numerical vectors
4. Similarity Calculation
	Compute Cosine Similarity between movie vectors
	Rank movies based on similarity scores
5. Recommendation System
	User inputs storyline
	Convert input into vector
	Compare with dataset
	Display Top 5 most similar movies
6. Streamlit Application
	Interactive user interface
	Accept storyline input
	Display recommended movie names and storylines

