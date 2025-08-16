import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity
import random
from faker import Faker
import base64
from io import BytesIO

# Set page configuration
st.set_page_config(
    page_title="Toy Recommendation System",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Function to generate sample data
@st.cache_data
def generate_sample_data():
    # Set seed for reproducibility
    np.random.seed(42)
    random.seed(42)
    fake = Faker()
    Faker.seed(42)

    # Define parameters
    num_users = 30
    num_toys = 50
    num_ratings = 100

    # Define toy categories
    categories = ['Action Figures', 'Board Games', 'Building Blocks', 'Dolls', 
                'Educational', 'Electronic', 'Outdoor', 'Plush Toys', 
                'Puzzles', 'Remote Control', 'Arts & Crafts', 'Vehicles']

    # Define age groups
    age_groups = ['0-2 years', '3-5 years', '6-8 years', '9-12 years', '13+ years']

    # Generate toy data
    toys = []
    for toy_id in range(1, num_toys + 1):
        category = random.choice(categories)
        age_group = random.choice(age_groups)
        
        # Price ranges based on category and age group
        base_price = random.uniform(10, 50)
        
        # Adjust price based on category
        if category in ['Electronic', 'Remote Control']:
            base_price *= 1.5
        elif category in ['Building Blocks', 'Educational']:
            base_price *= 1.2
        
        # Adjust price based on age group
        if age_group in ['9-12 years', '13+ years']:
            base_price *= 1.2
        
        # Round to 2 decimal places
        price = round(base_price, 2)
        
        # Generate toy name based on category
        if category == 'Action Figures':
            name = f"{random.choice(['Super', 'Mega', 'Ultimate', 'Amazing'])} {random.choice(['Hero', 'Warrior', 'Fighter', 'Defender'])} {random.choice(['Figure', 'Collection', 'Set'])}"
        elif category == 'Dolls':
            name = f"{random.choice(['Pretty', 'Fashion', 'Sweet', 'Lovely'])} {random.choice(['Princess', 'Baby', 'Friend', 'Fairy'])} {random.choice(['Doll', 'Set', 'Collection'])}"
        elif category == 'Building Blocks':
            name = f"{random.choice(['Creative', 'Master', 'Pro', 'Advanced'])} {random.choice(['Builder', 'Constructor', 'Engineer'])} {random.choice(['Blocks', 'Set', 'Kit'])}"
        else:
            name = f"{random.choice(['Fun', 'Magic', 'Wonder', 'Super', 'Deluxe'])} {category} {random.choice(['Toy', 'Set', 'Kit', 'Game'])}"
        
        # Generate random color for toy visualization
        color = f"#{random.randint(0, 255):02x}{random.randint(0, 255):02x}{random.randint(0, 255):02x}"
        
        toys.append({
            'toy_id': toy_id,
            'name': name,
            'category': category,
            'age_group': age_group,
            'price': price,
            'color': color
        })

    # Generate user data
    users = []
    for user_id in range(1, num_users + 1):
        # Generate random preferences for categories and age groups
        preferred_categories = random.sample(categories, random.randint(1, 3))
        preferred_age_groups = random.sample(age_groups, random.randint(1, 2))
        
        users.append({
            'user_id': user_id,
            'preferred_categories': preferred_categories,
            'preferred_age_groups': preferred_age_groups
        })

    # Generate ratings data
    ratings = []
    # Ensure each user rates at least one toy
    for user in users:
        user_id = user['user_id']
        
        # Find toys that match user's preferences
        matching_toys = [toy for toy in toys 
                        if toy['category'] in user['preferred_categories'] 
                        or toy['age_group'] in user['preferred_age_groups']]
        
        # If no matching toys, choose random toys
        if not matching_toys:
            matching_toys = random.sample(toys, min(3, len(toys)))
        
        # Rate some matching toys
        for toy in random.sample(matching_toys, min(len(matching_toys), random.randint(1, 5))):
            # Users tend to rate higher for preferred categories/age groups
            if (toy['category'] in user['preferred_categories'] and 
                toy['age_group'] in user['preferred_age_groups']):
                rating = random.randint(4, 5)
            else:
                rating = random.randint(1, 5)
                
            ratings.append({
                'user_id': user_id,
                'toy_id': toy['toy_id'],
                'rating': rating,
                'age_group': toy['age_group'],
                'category': toy['category'],
                'price': toy['price']
            })

    # Fill remaining ratings randomly to reach the desired count
    remaining_ratings = num_ratings - len(ratings)
    if remaining_ratings > 0:
        for _ in range(remaining_ratings):
            user_id = random.randint(1, num_users)
            toy = random.choice(toys)
            
            # Check if this user-toy pair already exists
            if not any(r['user_id'] == user_id and r['toy_id'] == toy['toy_id'] for r in ratings):
                rating = random.randint(1, 5)
                ratings.append({
                    'user_id': user_id,
                    'toy_id': toy['toy_id'],
                    'rating': rating,
                    'age_group': toy['age_group'],
                    'category': toy['category'],
                    'price': toy['price']
                })

    # Convert to DataFrames
    toys_df = pd.DataFrame(toys)
    users_df = pd.DataFrame(users)
    ratings_df = pd.DataFrame(ratings)
    
    return toys_df, users_df, ratings_df

# Generate sample data
toys_df, users_df, ratings_df = generate_sample_data()

# Function to create a toy image based on properties
def generate_toy_image(toy_info):
    plt.figure(figsize=(3, 3))
    
    # Basic shape based on category
    if toy_info['category'] == 'Action Figures':
        plt.plot([0.3, 0.5, 0.7, 0.5, 0.3], [0.2, 0.8, 0.2, 0.5, 0.2], linewidth=3, color=toy_info['color'])
    elif toy_info['category'] == 'Dolls':
        circle = plt.Circle((0.5, 0.7), 0.2, color=toy_info['color'])
        rectangle = plt.Rectangle((0.4, 0.2), 0.2, 0.5, color=toy_info['color'])
        plt.gca().add_patch(circle)
        plt.gca().add_patch(rectangle)
    elif toy_info['category'] == 'Building Blocks':
        for i in range(3):
            for j in range(2):
                rect = plt.Rectangle((0.2 + i*0.2, 0.3 + j*0.2), 0.18, 0.18, color=toy_info['color'])
                plt.gca().add_patch(rect)
    elif toy_info['category'] == 'Board Games':
        plt.gca().add_patch(plt.Rectangle((0.2, 0.2), 0.6, 0.6, color=toy_info['color']))
        for i in range(3):
            for j in range(3):
                plt.plot([0.2 + i*0.2, 0.2 + i*0.2], [0.2, 0.8], 'k-', linewidth=1)
                plt.plot([0.2, 0.8], [0.2 + j*0.2, 0.2 + j*0.2], 'k-', linewidth=1)
    elif toy_info['category'] == 'Plush Toys':
        circle = plt.Circle((0.5, 0.5), 0.3, color=toy_info['color'])
        ear1 = plt.Circle((0.35, 0.75), 0.1, color=toy_info['color'])
        ear2 = plt.Circle((0.65, 0.75), 0.1, color=toy_info['color'])
        plt.gca().add_patch(circle)
        plt.gca().add_patch(ear1)
        plt.gca().add_patch(ear2)
    elif toy_info['category'] == 'Electronic':
        rect = plt.Rectangle((0.3, 0.3), 0.4, 0.4, color=toy_info['color'])
        plt.gca().add_patch(rect)
        for i in range(2):
            for j in range(2):
                btn = plt.Circle((0.4 + i*0.2, 0.4 + j*0.2), 0.05, color='black')
                plt.gca().add_patch(btn)
    elif toy_info['category'] == 'Remote Control':
        car_body = plt.Rectangle((0.3, 0.3), 0.4, 0.2, color=toy_info['color'])
        wheel1 = plt.Circle((0.35, 0.25), 0.08, color='black')
        wheel2 = plt.Circle((0.65, 0.25), 0.08, color='black')
        plt.gca().add_patch(car_body)
        plt.gca().add_patch(wheel1)
        plt.gca().add_patch(wheel2)
    else:
        # Default shape for other categories
        plt.gca().add_patch(plt.Rectangle((0.3, 0.3), 0.4, 0.4, color=toy_info['color']))
    
    # Add toy ID and price
    plt.text(0.5, 0.1, f"ID: {toy_info['toy_id']}", horizontalalignment='center')
    plt.text(0.5, 0.9, f"${toy_info['price']:.2f}", horizontalalignment='center')
    
    plt.axis('off')
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    
    # Convert plot to image
    buf = BytesIO()
    plt.savefig(buf, format='png')
    plt.close()
    
    # Convert to base64 string
    img_str = base64.b64encode(buf.getvalue()).decode()
    
    return f"data:image/png;base64,{img_str}"

# Function to create user-item matrix
def create_user_item_matrix(ratings_df):
    # Create the matrix
    user_item_matrix = ratings_df.pivot_table(index='user_id', columns='toy_id', values='rating').fillna(0)
    return user_item_matrix

# Function to compute centered cosine similarity between users
def compute_centered_cosine_similarity(user_item_matrix):
    # Center the ratings by subtracting the mean rating for each user
    user_means = user_item_matrix.mean(axis=1)
    centered_matrix = user_item_matrix.sub(user_means, axis=0)
    
    # Handle users who have rated no items or all the same rating
    centered_matrix = centered_matrix.fillna(0)
    
    # Compute the cosine similarity
    user_similarity = pd.DataFrame(
        cosine_similarity(centered_matrix),
        index=centered_matrix.index,
        columns=centered_matrix.index
    )
    
    return user_similarity

# Function to get recommendations for a user using centered cosine similarity
def get_recommendations(user_id, user_item_matrix, user_similarity, toys_df, top_n=5):
    if user_id not in user_item_matrix.index:
        return None
    
    # Get the target user's ratings
    user_ratings = user_item_matrix.loc[user_id]
    
    # Get items not rated by the target user
    not_rated_items = user_ratings[user_ratings == 0].index
    
    # Get the target user's mean rating
    user_mean = user_ratings[user_ratings > 0].mean()
    if pd.isna(user_mean):
        user_mean = 0
    
    # Calculate predicted ratings for not-rated items
    predicted_ratings = {}
    
    for item in not_rated_items:
        # Get users who rated this item
        item_raters = user_item_matrix[user_item_matrix[item] > 0].index
        
        # Skip if no one has rated this item
        if len(item_raters) == 0:
            continue
        
        # Get similarities between the target user and item raters
        similarities = user_similarity.loc[user_id, item_raters]
        
        # Skip if all similarities are 0
        if (similarities == 0).all():
            continue
        
        # Get the ratings of item raters
        ratings = user_item_matrix.loc[item_raters, item]
        
        # Get means of item raters
        rater_means = user_item_matrix.loc[item_raters].mean(axis=1)
        
        # Calculate centered ratings
        centered_ratings = ratings - rater_means
        
        # Calculate weighted average
        numerator = (similarities * centered_ratings).sum()
        denominator = similarities.abs().sum()
        
        if denominator > 0:
            predicted_rating = user_mean + numerator / denominator
            
            # Ensure rating is within bounds
            predicted_rating = max(1, min(5, predicted_rating))
            
            # Get toy info
            toy_info = toys_df[toys_df['toy_id'] == item].iloc[0].to_dict()
            
            predicted_ratings[item] = {
                'predicted_rating': predicted_rating,
                'toy_info': toy_info
            }
    
    # Sort by predicted rating and return top N
    sorted_recommendations = sorted(predicted_ratings.items(), 
                                  key=lambda x: x[1]['predicted_rating'], 
                                  reverse=True)[:top_n]
    
    return sorted_recommendations

# Streamlit UI
st.title("🧸 Toy Recommendation System")
st.write("A collaborative filtering recommendation system using centered cosine similarity")

# Sidebar for user selection and filters
st.sidebar.header("User Selection")
user_id = st.sidebar.selectbox("Select User ID", sorted(ratings_df['user_id'].unique()))

# Show user's previous ratings
st.sidebar.subheader("User's Previous Ratings")
user_ratings = ratings_df[ratings_df['user_id'] == user_id].sort_values('rating', ascending=False)

if not user_ratings.empty:
    for _, row in user_ratings.iterrows():
        toy_info = toys_df[toys_df['toy_id'] == row['toy_id']].iloc[0]
        st.sidebar.markdown(f"**{toy_info['name']}** (ID: {row['toy_id']}): ⭐ {row['rating']}")
else:
    st.sidebar.write("This user has no ratings yet.")

# Filtering options
st.sidebar.header("Filter Recommendations")
category_filter = st.sidebar.multiselect(
    "By Category", 
    options=sorted(toys_df['category'].unique()),
    default=[]
)

age_group_filter = st.sidebar.multiselect(
    "By Age Group", 
    options=sorted(toys_df['age_group'].unique()),
    default=[]
)

price_range = st.sidebar.slider(
    "Price Range ($)",
    min_value=float(toys_df['price'].min()),
    max_value=float(toys_df['price'].max()),
    value=(float(toys_df['price'].min()), float(toys_df['price'].max()))
)

# Create user-item matrix
user_item_matrix = create_user_item_matrix(ratings_df)

# Compute user similarity
user_similarity = compute_centered_cosine_similarity(user_item_matrix)

# Get recommendations
recommendations = get_recommendations(user_id, user_item_matrix, user_similarity, toys_df)

# Display recommendations
if recommendations:
    st.subheader("Top Recommendations")
    
    # Apply filters to recommendations
    filtered_recommendations = []
    for toy_id, rec_info in recommendations:
        toy_info = rec_info['toy_info']
        
        # Apply filters
        if category_filter and toy_info['category'] not in category_filter:
            continue
        if age_group_filter and toy_info['age_group'] not in age_group_filter:
            continue
        if toy_info['price'] < price_range[0] or toy_info['price'] > price_range[1]:
            continue
        
        filtered_recommendations.append((toy_id, rec_info))
    
    # Display filtered recommendations
    if filtered_recommendations:
        # Create columns for displaying toy recommendations
        cols = st.columns(min(5, len(filtered_recommendations)))
        
        for i, (toy_id, rec_info) in enumerate(filtered_recommendations):
            toy_info = rec_info['toy_info']
            predicted_rating = rec_info['predicted_rating']
            
            # Generate toy image
            image = generate_toy_image(toy_info)
            
            with cols[i % len(cols)]:
                st.image(image, use_column_width=True)
                st.markdown(f"**{toy_info['name']}**")
                st.write(f"Category: {toy_info['category']}")
                st.write(f"Age Group: {toy_info['age_group']}")
                st.write(f"Price: ${toy_info['price']:.2f}")
                st.write(f"Predicted Rating: ⭐ {predicted_rating:.2f}")
    else:
        st.info("No recommendations match your filters. Try adjusting them.")

    # Add visualization of the recommendation process
    st.subheader("Understanding the Recommendation Process")
    
    # Visualize user similarity
    st.write("#### User Similarity Matrix")
    st.write("This heatmap shows how similar users are to each other based on their rating patterns.")
    
    # Create a copy of the similarity matrix for visualization
    sim_matrix_display = user_similarity.copy()
    
    # Highlight the current user
    plt.figure(figsize=(10, 8))
    mask = np.zeros_like(sim_matrix_display)
    np.fill_diagonal(mask, 1)  # Mask the diagonal
    
    sns.heatmap(sim_matrix_display, annot=False, cmap="YlGnBu", mask=mask)
    plt.title(f"User Similarity Matrix (User {user_id} highlighted)")
    plt.tight_layout()
    
    # Highlight the current user
    plt.gca().add_patch(plt.Rectangle((user_id-1, 0), 1, len(user_similarity), 
                                     fill=False, edgecolor='red', lw=2))
    plt.gca().add_patch(plt.Rectangle((0, user_id-1), len(user_similarity), 1, 
                                     fill=False, edgecolor='red', lw=2))
    
    st.pyplot(plt)
    
    # Show most similar users
    similar_users = user_similarity.loc[user_id].sort_values(ascending=False)
    similar_users = similar_users[similar_users.index != user_id].head(5)
    
    st.write("#### Most Similar Users")
    st.write(f"These users have rating patterns most similar to User {user_id}:")
    
    for similar_user, similarity in similar_users.items():
        st.write(f"User {similar_user}: Similarity = {similarity:.4f}")
    
    # Show rating distribution
    st.write("#### Rating Distribution")
    plt.figure(figsize=(10, 6))
    sns.histplot(ratings_df['rating'], bins=5, kde=True)
    plt.title("Distribution of Ratings in the Dataset")
    plt.xlabel("Rating")
    plt.ylabel("Count")
    st.pyplot(plt)
    
    # Explain the collaborative filtering approach
    st.markdown("""
    ### How Centered Cosine Similarity Works
    
    1. **User-Item Matrix**: We create a matrix where rows are users, columns are toys, and cells contain ratings
    
    2. **Centering**: For each user, we subtract their average rating from all their ratings. This helps account for user bias (some users tend to rate everything higher or lower)
    
    3. **Similarity Calculation**: We calculate how similar users are to each other based on their centered ratings using cosine similarity
    
    4. **Prediction**: To predict how a user would rate a toy they haven't seen:
       - We find users who rated that toy
       - We weight their (centered) ratings by their similarity to our target user
       - We add this weighted sum back to our target user's average rating
    
    5. **Recommendation**: We predict ratings for all toys the user hasn't rated, and recommend the ones with highest predicted ratings
    """)
    
else:
    st.error(f"User {user_id} not found in the dataset or no recommendations could be generated.")

# Add dataset exploration section
st.header("Dataset Overview")

tab1, tab2, tab3 = st.tabs(["Toys Dataset", "Users Dataset", "Ratings Dataset"])

with tab1:
    st.dataframe(toys_df)
    
    # Category distribution
    st.subheader("Category Distribution")
    plt.figure(figsize=(10, 6))
    category_counts = toys_df['category'].value_counts()
    plt.pie(category_counts, labels=category_counts.index, autopct='%1.1f%%')
    plt.title("Distribution of Toy Categories")
    st.pyplot(plt)

with tab2:
    # Display simplified user data
    user_data_display = pd.DataFrame({
        'user_id': users_df['user_id'],
        'num_preferred_categories': users_df['preferred_categories'].apply(len),
        'num_preferred_age_groups': users_df['preferred_age_groups'].apply(len)
    })
    st.dataframe(user_data_display)

with tab3:
    st.dataframe(ratings_df)
    
    # Rating distribution by category
    st.subheader("Average Rating by Category")
    plt.figure(figsize=(12, 6))
    category_ratings = ratings_df.groupby('category')['rating'].mean().sort_values(ascending=False)
    sns.barplot(x=category_ratings.index, y=category_ratings.values)
    plt.xticks(rotation=45, ha='right')
    plt.title("Average Rating by Toy Category")
    plt.tight_layout()
    st.pyplot(plt)

# Footer
st.markdown("---")
st.caption("Toy Recommendation System using Collaborative Filtering with Centered Cosine Similarity")
st.caption("Created as a demonstration of recommendation systems.")