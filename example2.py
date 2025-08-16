import pandas as pd
import numpy as np
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from scipy import sparse
import os
import requests
from PIL import Image, ImageDraw, ImageFont
import io
import random

# Dataset Path
dataset_path = "toy_recommendation_dataset.csv"

# Load dataset
df = pd.read_csv(dataset_path)

# Add age category if not already present
if 'age_category' not in df.columns:
    # Generate random age categories for demonstration
    age_categories = ['0-2 years', '3-5 years', '6-8 years', '9-12 years', '12+ years']
    df['age_category'] = [random.choice(age_categories) for _ in range(len(df))]

# Show dataset sample
st.write("### Sample Data")
st.dataframe(df.head())

# Create utility matrix: users as rows, toys as columns, ratings as values
def create_utility_matrix(df):
    # Create a pivot table
    utility_matrix = df.pivot_table(index='user_id', columns='toy_id', values='rating', fill_value=0)
    return utility_matrix

# Center the ratings (subtract mean rating of each user)
def center_ratings(utility_matrix):
    # Calculate mean rating for each user
    user_means = utility_matrix.mean(axis=1)
    
    # Center the ratings by subtracting user mean
    centered_matrix = utility_matrix.sub(user_means, axis=0)
    
    # Replace NaN with 0 (for users who didn't rate certain toys)
    centered_matrix = centered_matrix.fillna(0)
    
    return centered_matrix, user_means

# Build the model
utility_matrix = create_utility_matrix(df)
centered_matrix, user_means = center_ratings(utility_matrix)

# Convert to sparse matrix for efficiency
sparse_centered_matrix = sparse.csr_matrix(centered_matrix.values)

# Calculate cosine similarity between toys
toy_similarity = cosine_similarity(sparse_centered_matrix.T)
toy_similarity_df = pd.DataFrame(toy_similarity, index=centered_matrix.columns, columns=centered_matrix.columns)

# Report model statistics
st.write(f"### Model Information")
st.write(f"Number of users: {utility_matrix.shape[0]}")
st.write(f"Number of toys: {utility_matrix.shape[1]}")
st.write(f"Sparsity: {(1 - (df.shape[0] / (utility_matrix.shape[0] * utility_matrix.shape[1]))) * 100:.2f}%")

# Function to fetch real toy images
def get_toy_image(toy_id):
    # First, try to load from local storage if images are saved locally
    local_path = f"toy_images/{toy_id}.jpg"
    if os.path.exists(local_path):
        try:
            with open(local_path, "rb") as f:
                return f.read()
        except:
            pass
    
    # If no local image, try to fetch from a hypothetical API
    # Replace this URL with your actual image source
    try:
        response = requests.get(f"https://example.com/api/toy-images/{toy_id}.jpg", timeout=3)
        if response.status_code == 200:
            return response.content
    except:
        pass
    
    # If all fails, create a placeholder image
    return create_placeholder_image(toy_id)

# Function to create a placeholder image for toys (as fallback)
def create_placeholder_image(toy_id, width=200, height=200):
    # Create a blank image with color based on age category
    color_map = {
        '0-2 years': (255, 200, 200),  # Light pink
        '3-5 years': (200, 255, 200),  # Light green
        '6-8 years': (200, 200, 255),  # Light blue
        '9-12 years': (255, 255, 200), # Light yellow
        '12+ years': (255, 200, 255)   # Light purple
    }
    
    # Get the age category for this toy
    toy_data = df[df['toy_id'] == toy_id]
    if len(toy_data) > 0 and 'age_category' in toy_data.columns:
        age_cat = toy_data.iloc[0]['age_category']
        bg_color = color_map.get(age_cat, (random.randint(180, 255), random.randint(180, 255), random.randint(180, 255)))
    else:
        bg_color = (random.randint(180, 255), random.randint(180, 255), random.randint(180, 255))
    
    image = Image.new('RGB', (width, height), color=bg_color)
    
    # Create drawing context
    draw = ImageDraw.Draw(image)
    
    # Draw border
    draw.rectangle([(0, 0), (width-1, height-1)], outline=(100, 100, 100), width=2)
    
    # Add toy ID and age category text
    try:
        # Try to use a font
        font = ImageFont.truetype("Arial", 30)
        draw.text((width//4, height//3), f"Toy #{toy_id}", fill=(50, 50, 50), font=font)
        
        if len(toy_data) > 0 and 'age_category' in toy_data.columns:
            draw.text((width//4, height//2), f"{toy_data.iloc[0]['age_category']}", fill=(50, 50, 50), font=font)
    except:
        # Fallback if font fails
        draw.text((width//4, height//3), f"Toy #{toy_id}", fill=(50, 50, 50))
        if len(toy_data) > 0 and 'age_category' in toy_data.columns:
            draw.text((width//4, height//2), f"{toy_data.iloc[0]['age_category']}", fill=(50, 50, 50))
    
    # Convert to bytes for Streamlit
    img_byte_arr = io.BytesIO()
    image.save(img_byte_arr, format='PNG')
    return img_byte_arr.getvalue()

# Function to get top-N recommendations for a user using centered cosine similarity
def get_top_n_recommendations(user_id, n=5, age_filter=None):
    if user_id not in centered_matrix.index:
        # For new users, recommend popular toys
        toy_popularity = df.groupby('toy_id')['rating'].count().sort_values(ascending=False)
        top_toys = list(toy_popularity.index)[:n]
        if age_filter:
            # Filter by age category
            age_filtered_toys = df[df['age_category'] == age_filter]['toy_id'].unique()
            top_toys = [t for t in top_toys if t in age_filtered_toys]
            # If not enough toys match the filter, add more
            if len(top_toys) < n:
                remaining_toys = [t for t in toy_popularity.index if t in age_filtered_toys and t not in top_toys]
                top_toys.extend(remaining_toys[:n-len(top_toys)])
        return top_toys[:n]
    
    # For existing users, use collaborative filtering with centered cosine similarity
    user_ratings = centered_matrix.loc[user_id]
    user_rated_toys = user_ratings[user_ratings != 0].index
    
    # Calculate predicted ratings using weighted average of similar toy ratings
    predicted_ratings = {}
    
    for toy_id in centered_matrix.columns:
        if toy_id in user_rated_toys:
            continue  # Skip toys the user has already rated
        
        # Skip toys that don't match the age filter
        if age_filter:
            toy_age = df[df['toy_id'] == toy_id]['age_category'].iloc[0] if len(df[df['toy_id'] == toy_id]) > 0 else None
            if toy_age != age_filter:
                continue
        
        # Get similarity scores for this toy with all rated toys
        similarity_scores = []
        weighted_ratings = []
        
        for rated_toy in user_rated_toys:
            sim_score = toy_similarity_df.loc[toy_id, rated_toy]
            if not np.isnan(sim_score) and sim_score > 0:  # Consider only positive similarities
                user_rating = user_ratings[rated_toy]
                similarity_scores.append(sim_score)
                weighted_ratings.append(sim_score * user_rating)
        
        if similarity_scores:
            # Weighted average prediction
            predicted_rating = sum(weighted_ratings) / sum(similarity_scores)
            # Add back the user's mean rating for absolute rating
            predicted_rating += user_means[user_id]
            predicted_ratings[toy_id] = predicted_rating
    
    # Sort toys by predicted rating
    sorted_predictions = sorted(predicted_ratings.items(), key=lambda x: x[1], reverse=True)
    top_toys = [toy[0] for toy in sorted_predictions[:n]]
    
    # If we don't have enough recommendations, add popular toys
    if len(top_toys) < n:
        toy_popularity = df.groupby('toy_id')['rating'].count().sort_values(ascending=False)
        additional_toys = [t for t in toy_popularity.index if t not in user_rated_toys and t not in top_toys]
        if age_filter:
            additional_toys = [t for t in additional_toys if df[df['toy_id'] == t]['age_category'].iloc[0] == age_filter]
        top_toys.extend(additional_toys[:n-len(top_toys)])
    
    return top_toys[:n]

# Function to display toy with image
def display_toy_recommendation(toy_id):
    toy_data = df[df['toy_id'] == toy_id]
    
    if len(toy_data) == 0:
        st.error(f"No data found for Toy ID {toy_id}")
        return
    
    toy_data = toy_data.iloc[0]
    
    # Create columns for layout
    col1, col2 = st.columns([1, 3])
    
    with col1:
        # Use real image or generated placeholder
        st.image(get_toy_image(toy_id), caption=f"Toy ID: {toy_id}", width=150)
    
    with col2:
        # Display toy information
        st.subheader(f"Toy ID: {toy_id}")
        
        # Get average rating for this toy
        avg_rating = df[df['toy_id'] == toy_id]['rating'].mean()
        st.write(f"Average Rating: {avg_rating:.1f}/5.0")
        
        # Display number of ratings
        num_ratings = len(df[df['toy_id'] == toy_id])
        st.write(f"Number of ratings: {num_ratings}")
        
        # Display age category
        if 'age_category' in df.columns:
            st.write(f"Age Category: {toy_data['age_category']}")
        
        # Display popularity rank
        toy_popularity = df.groupby('toy_id')['rating'].count().sort_values(ascending=False)
        rank = list(toy_popularity.index).index(toy_id) + 1 if toy_id in toy_popularity.index else "Unknown"
        st.write(f"Popularity Rank: #{rank}")

# Streamlit UI
st.title("🎲 AI-Powered Toy Recommendation System")

# Add sidebar for filtering options
st.sidebar.header("Options")
recommendation_count = st.sidebar.slider("Number of recommendations", 1, 10, 5)

# Age category filter
if 'age_category' in df.columns:
    age_categories = ['All Ages'] + sorted(df['age_category'].unique().tolist())
    selected_age = st.sidebar.selectbox("Filter by Age Category", age_categories)
    age_filter = None if selected_age == 'All Ages' else selected_age
else:
    age_filter = None

# Main content
user_id = st.number_input("Enter User ID:", min_value=int(df['user_id'].min()) if not df['user_id'].empty else 1, 
                         max_value=int(df['user_id'].max()) if not df['user_id'].empty else 100, step=1)

if st.button("Get Recommendations"):
    recommendations = get_top_n_recommendations(user_id, recommendation_count, age_filter)
    
    if not recommendations:
        st.write("No recommendations found for this user with the selected filters.")
    else:
        st.write(f"### Recommended Toys for User {user_id}:")
        
        # Display each recommended toy with its image
        for toy_id in recommendations:
            st.write("---")
            display_toy_recommendation(toy_id)
        
        # Show user rating history
        st.write("### User Rating History")
        user_ratings = df[df['user_id'] == user_id].sort_values('rating', ascending=False)
        if len(user_ratings) > 0:
            st.dataframe(user_ratings[['toy_id', 'rating', 'age_category']])
        else:
            st.write("This user has no rating history.")

# Add section to explore toys by age category
st.sidebar.markdown("---")
if st.sidebar.checkbox("Explore Toys by Age Category"):
    st.markdown("## Explore Toys by Age Category")
    
    if 'age_category' in df.columns:
        explore_age = st.selectbox("Select Age Category to Explore", sorted(df['age_category'].unique().tolist()))
        
        toys_in_category = df[df['age_category'] == explore_age]['toy_id'].unique()
        st.write(f"Found {len(toys_in_category)} toys in the '{explore_age}' category")
        
        # Show top-rated toys in this category
        top_toys = df[df['age_category'] == explore_age].groupby('toy_id')['rating'].mean().sort_values(ascending=False).head(5)
        
        if not top_toys.empty:
            st.write("### Top Rated Toys in this Category:")
            for toy_id in top_toys.index:
                st.write("---")
                display_toy_recommendation(toy_id)
        else:
            st.write("No toys found in this category.")
    else:
        st.write("Age category information is not available in the dataset.")