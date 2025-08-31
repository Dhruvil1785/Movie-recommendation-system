import pandas as pd
import numpy as np

movies = pd.read_csv('C:/Users/Dhruvil/OneDrive/Desktop/Project/tmdb_5000_movies.csv/tmdb_5000_movies.csv')
credits = pd.read_csv('C:/Users/Dhruvil/OneDrive/Desktop/Project/tmdb_5000_credits.csv/tmdb_5000_credits.csv')

# print(movies.head(1))
# print(credits.head(1))

movies = movies.merge(credits, on='title')

# print(movies['original_language'].value_counts())
# movies.info()    will give all information about the dataset

# print(movies.shape)
# print(movies.head(1))

# genres
# id
# keywords
# title
# overview
# cast
# crew

movies = movies[['movie_id','title','overview','genres','keywords','cast','crew']]

# print(movies.shape)
# print(movies.head())

movies.isnull().sum()           # Check for null values
movies.dropna(inplace=True)     # Remove rows with null values

# print(movies.isnull().sum())
movies.duplicated().sum()        # Check for duplicate rows

# In pandas, .loc and .iloc are two primary methods used for selecting data from a DataFrame or Series
# .loc is label-based, while .iloc is position-based

# print(movies.iloc[0].genres) 

import ast   # convert string representation of list to list

def convert(obj):
    L = []
    for i in ast.literal_eval(obj):
        L.append(i['name'])
    return L

movies['genres'] = movies['genres'].apply(convert)
movies['keywords'] = movies['keywords'].apply(convert)
# print(movies.head())
# print(movies['cast'][0])

def convert3(obj):
    L = []
    counter = 0
    for i in ast.literal_eval(obj):
        if counter != 3:
            L.append(i['name'])
        counter += 1
        if counter == 5:
            break
    return L 

movies['cast'] = movies['cast'].apply(convert3)

def fetch_director(obj):
    L = []
    for i in ast.literal_eval(obj):
        if i['job'] == 'Director':
            L.append(i['name'])
            break
    return L

movies['crew'] = movies['crew'].apply(fetch_director)

# print(movies.head())

movies['overview'] = movies['overview'].apply(lambda x: x.split())  # Convert overview to list of words

movies['genres'] = movies['genres'].apply(lambda x: [i.replace(" ", "") for i in x]) # Remove spaces in genre names
movies['keywords'] = movies['keywords'].apply(lambda x: [i.replace(" ", "") for i in x]) 
movies['cast'] = movies['cast'].apply(lambda x: [i.replace(" ", "") for i in x]) 
movies['crew'] = movies['crew'].apply(lambda x: [i.replace(" ", "") for i in x]) 

movies['tags'] = movies['genres'] + movies['keywords'] + movies['cast'] + movies['crew'] + movies['overview']
# print(movies.head())


import nltk
from nltk.stem.porter import PorterStemmer
ps = PorterStemmer()
#[dance][dancing][danced]
#[dance][dance][dance]

new_df = movies[['movie_id','title','tags']]
new_df['tags'] = new_df['tags'].apply(lambda x: " ".join(x))  # Join list of tags into a single string
new_df['tags'] = new_df['tags'].apply(lambda x: x.lower())  # Convert to lowercase

  

from sklearn.feature_extraction.text import CountVectorizer
cv = CountVectorizer(max_features=5000, stop_words='english')

vectors = cv.fit_transform(new_df['tags']).toarray()
cv.get_feature_names_out()        

def stem(text):
    y=[]
    for i in text.split():
        y.append(ps.stem(i))
    return " ".join(y)


new_df['tags'] = new_df['tags'].apply(stem)
# print(new_df['tags'].head())

from sklearn.metrics.pairwise import cosine_similarity     # To measure the distance between two vectors 

similarity = cosine_similarity(vectors)

# print(sorted(list(enumerate(similarity[0])),reverse=True,key=lambda x: x[1])[1:6])  # Get the similarity scores for the first movie

def recommend(movie):
    movie_index = new_df[new_df['title'] == movie].index[0]
    distances = similarity[movie_index]
    movies_list = sorted(list(enumerate(distances)),reverse=True,key=lambda x: x[1])[1:6]

    for i in movies_list:
        print(new_df.iloc[i[0]].title)

print(recommend('Batman Begins'))  # Example usage of the recommend function
