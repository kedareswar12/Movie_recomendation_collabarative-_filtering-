import pandas as pd
import numpy as np
import random
from faker import Faker

# Set seed for reproducibility
np.random.seed(42)
random.seed(42)
fake = Faker()
Faker.seed(42)

# Define parameters
num_users = 30
num_toys = 50
num_ratings = 100  # Total number of ratings to generate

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
    
    # Generate placeholder image URL (in a real system, this would point to actual images)
    image_url = f"https://example.com/toy_images/{toy_id}.jpg"
    
    toys.append({
        'toy_id': toy_id,
        'name': name,
        'category': category,
        'age_group': age_group,
        'price': price,
        'image_url': image_url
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

# Display sample of ratings data
print(f"Generated {len(ratings_df)} ratings")
print("\nSample Ratings Data:")
print(ratings_df[['user_id', 'toy_id', 'rating', 'age_group', 'category', 'price']].head(10))

# Save to CSV files
toys_df.to_csv('toys_data.csv', index=False)
users_df.to_csv('users_data.csv', index=False)
ratings_df.to_csv('ratings_data.csv', index=False)

print("\nData files have been saved to: toys_data.csv, users_data.csv, and ratings_data.csv")

# Function to get toy recommendations for a user based on collaborative filtering
def get_toy_recommendations(user_id, ratings_df, toys_df, num_recommendations=5):
    """
    Simple user-based collaborative filtering recommendation system
    """
    # Create user-item matrix
    user_item_matrix = ratings_df.pivot_table(index='user_id', columns='toy_id', values='rating').fillna(0)
    
    # Get the target user's ratings
    if user_id not in user_item_matrix.index:
        print(f"User {user_id} not found in ratings data.")
        return None
    
    user_ratings = user_item_matrix.loc[user_id]
    
    # Calculate similarity with other users
    user_similarities = {}
    for other_user in user_item_matrix.index:
        if other_user != user_id:
            other_ratings = user_item_matrix.loc[other_user]
            # Calculate cosine similarity
            dot_product = np.dot(user_ratings, other_ratings)
            norm_user = np.linalg.norm(user_ratings)
            norm_other = np.linalg.norm(other_ratings)
            
            # Avoid division by zero
            if norm_user > 0 and norm_other > 0:
                similarity = dot_product / (norm_user * norm_other)
                user_similarities[other_user] = similarity
    
    # Get toys rated by similar users but not by the target user
    rated_toys = set(ratings_df[ratings_df['user_id'] == user_id]['toy_id'])
    recommendations = {}
    
    for other_user, similarity in user_similarities.items():
        if similarity > 0:  # Only consider users with positive similarity
            other_user_ratings = ratings_df[ratings_df['user_id'] == other_user]
            
            for _, row in other_user_ratings.iterrows():
                if row['toy_id'] not in rated_toys:
                    # Weight the rating by similarity
                    weighted_rating = row['rating'] * similarity
                    
                    if row['toy_id'] in recommendations:
                        recommendations[row['toy_id']]['weighted_sum'] += weighted_rating
                        recommendations[row['toy_id']]['similarity_sum'] += similarity
                    else:
                        recommendations[row['toy_id']] = {
                            'weighted_sum': weighted_rating,
                            'similarity_sum': similarity,
                            'toy_info': toys_df[toys_df['toy_id'] == row['toy_id']].iloc[0].to_dict()
                        }
    
    # Calculate predicted ratings
    for toy_id in recommendations:
        recommendations[toy_id]['predicted_rating'] = recommendations[toy_id]['weighted_sum'] / recommendations[toy_id]['similarity_sum']
    
    # Sort by predicted rating and return top recommendations
    sorted_recommendations = sorted(recommendations.items(), key=lambda x: x[1]['predicted_rating'], reverse=True)
    
    # Return top N recommendations
    result = []
    for toy_id, info in sorted_recommendations[:num_recommendations]:
        toy_info = info['toy_info']
        result.append({
            'toy_id': toy_id,
            'name': toy_info['name'],
            'category': toy_info['category'],
            'age_group': toy_info['age_group'],
            'price': toy_info['price'],
            'image_url': toy_info['image_url'],
            'predicted_rating': round(info['predicted_rating'], 2)
        })
    
    return result

# Example of getting recommendations for a user
test_user_id = 5
recommendations = get_toy_recommendations(test_user_id, ratings_df, toys_df)

print(f"\nTop 5 toy recommendations for user {test_user_id}:")
if recommendations:
    for i, rec in enumerate(recommendations, 1):
        print(f"{i}. {rec['name']} (ID: {rec['toy_id']})")
        print(f"   Category: {rec['category']}, Age Group: {rec['age_group']}, Price: ${rec['price']}")
        print(f"   Predicted Rating: {rec['predicted_rating']}")
        print(f"   Image URL: {rec['image_url']}")
        print()