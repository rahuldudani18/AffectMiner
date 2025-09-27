import streamlit as st
import pickle
import re
import time # Added for rate limit handling
from sklearn.feature_extraction.text import TfidfVectorizer
from nltk.corpus import stopwords
import nltk
import tweepy
from tweepy.errors import TooManyRequests # Added for specific error handling

# 🔹 Initialize Tweepy client (replace with your actual bearer token)
# IMPORTANT: This token is public, so ensure you replace it with a valid one.
client = tweepy.Client(bearer_token="")

# Download stopwords once, using Streamlit's caching
@st.cache_resource
def load_stopwords():
    nltk.download('stopwords')
    return stopwords.words('english')

# Load model and vectorizer once
@st.cache_resource
def load_model_and_vectorizer():
    # Note: These files (model.pkl, vectorizer.pkl) must be present locally.
    try:
        with open('model.pkl', 'rb') as model_file:
            model = pickle.load(model_file)
        with open('vectorizer.pkl', 'rb') as vectorizer_file:
            vectorizer = pickle.load(vectorizer_file)
        return model, vectorizer
    except FileNotFoundError:
        st.error("Error: model.pkl or vectorizer.pkl not found. Please ensure they are in the same directory.")
        return None, None

# Define sentiment prediction function
def predict_sentiment(text, model, vectorizer, stop_words):
    if not model or not vectorizer:
        return "Analysis Failed (Model Not Loaded)"

    # Preprocess text
    text = re.sub('[^a-zA-Z]', ' ', text)
    text = text.lower()
    text = text.split()
    text = [word for word in text if word not in stop_words]
    text = ' '.join(text)
    text = [text]
    text_vectorized = vectorizer.transform(text)
    
    # Predict sentiment
    sentiment = model.predict(text_vectorized)
    return "Negative" if sentiment == 0 else "Positive"

# 🔹 Fetch tweets using Tweepy with Retry Logic
def fetch_tweets(username, limit=5, max_retries=3, initial_delay=5):
    tweets_texts = []
    
    for attempt in range(max_retries):
        try:
            # 1. Get user ID
            user = client.get_user(username=username)
            if user and user.data:
                # 2. Get user's tweets
                tweets = client.get_users_tweets(
                    id=user.data.id,
                    max_results=min(limit, 100),
                    tweet_fields=["text"]
                )
                if tweets.data:
                    tweets_texts = [t.text for t in tweets.data]
                return tweets_texts # Success, return tweets
        
        except TooManyRequests as e:
            # Handle rate limiting specifically
            wait_time = initial_delay * (2**attempt)
            st.warning(f"Rate limit hit (429 Error). Retrying in {wait_time} seconds (Attempt {attempt + 1}/{max_retries})...")
            if attempt < max_retries - 1:
                time.sleep(wait_time)
            else:
                st.error("Maximum retries reached. Please try again later or check your API limits.")
                return [] # Final failure
                
        except Exception as e:
            st.error(f"Error fetching tweets or user: {e}")
            return [] # Other error, stop trying

    return tweets_texts

# Function to create a colored card (Reverted to simpler, functional style)
def create_card(tweet_text, sentiment):
    color = "green" if sentiment == "Positive" else "red"
    card_html = f"""
    <div style="background-color: {color}; padding: 10px; border-radius: 5px; margin: 10px 0;">
        <h5 style="color: white;">{sentiment} Sentiment</h5>
        <p style="color: white;">{tweet_text}</p>
    </div>
    """
    return card_html

# Main app logic (Reverted UI elements)
def main():
    st.title("X (Twitter) Sentiment Analysis")

    # Load stopwords, model, vectorizer
    stop_words = load_stopwords()
    model, vectorizer = load_model_and_vectorizer()

    if not model or not vectorizer:
        return # Exit if models didn't load

    # User input: either text input or Twitter username
    option = st.selectbox(
        "Choose an option", 
        ["Input text", "Get tweets from user"],
        key='analysis_mode'
    )
    
    if option == "Input text":
        text_input = st.text_area("Enter text to analyze sentiment")
        
        if st.button("Analyze"): # Reverted button text
            if text_input.strip():
                with st.spinner('Analyzing sentiment...'):
                    sentiment = predict_sentiment(text_input, model, vectorizer, stop_words)
                
                st.write(f"Sentiment: {sentiment}") # Reverted to simple st.write
            else:
                st.warning("Please enter some text to analyze.")

    elif option == "Get tweets from user": # Reverted option text
        username = st.text_input("Enter X (Twitter) username (without @)")
        
        if st.button("Fetch Tweets"): # Reverted button text
            if username.strip():
                with st.spinner(f"Fetching tweets for @{username} (might retry due to rate limits)..."):
                    tweets_data = fetch_tweets(username.strip(), limit=5)
                    
                    if tweets_data:
                        for tweet_text in tweets_data:
                            sentiment = predict_sentiment(tweet_text, model, vectorizer, stop_words)
                            card_html = create_card(tweet_text, sentiment)
                            st.markdown(card_html, unsafe_allow_html=True)
                        
                    else:
                        st.write("No tweets found, or an error/rate limit block occurred.")
            else:
                st.warning("Please enter a username.")

if __name__ == "__main__":
    main()
