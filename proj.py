import pandas as pd
import numpy as np
import streamlit as st
from surprise import Dataset, Reader, SVD
from surprise.model_selection import train_test_split
from surprise import accuracy

# Dataset Path
dataset_path = "toy_recommendation_dataset.csv"

# Load dataset
df = pd.read_csv(dataset_path)

# Show dataset sample
st.write("### Sample Data")
st.dataframe(df.head())

# Convert dataset into Surprise format
reader = Reader(rating_scale=(1, 5))
data = Dataset.load_from_df(df[['user_id', 'toy_id', 'rating']], reader)

# Train-Test Split
trainset, testset = train_test_split(data, test_size=0.2)

# Train the SVD model
model = SVD()
model.fit(trainset)

# Predictions
predictions = model.test(testset)

# Evaluate Model
rmse = accuracy.rmse(predictions)
st.write(f"### Model RMSE: {rmse}")

# Function to get top-N recommendations for a user
def get_top_n_recommendations(user_id, n=5):
    unique_toys = df['toy_id'].unique()
    toy_predictions = [(toy, model.predict(user_id, toy).est) for toy in unique_toys]
    top_toys = sorted(toy_predictions, key=lambda x: x[1], reverse=True)[:n]
    return [toy[0] for toy in top_toys]

# Streamlit UI
st.title("🎲 AI-Powered Toy Recommendation System")

user_id = st.number_input("Enter User ID:", min_value=int(df['user_id'].min()), max_value=int(df['user_id'].max()), step=1)

if st.button("Get Recommendations"):
    recommendations = get_top_n_recommendations(user_id)
    st.write(f"### Recommended Toy IDs for User {user_id}:")
    st.write(recommendations)