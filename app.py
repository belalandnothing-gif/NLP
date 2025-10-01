
from flask import Flask, request, jsonify
import joblib
import re
import spacy

app = Flask(__name__)

# Load trained model and vectorizer
model = joblib.load("twitter_sentiment_classifier.pkl")
vectorizer = joblib.load("tfidf_vectorizer.pkl")
nlp = spacy.load("en_core_web_sm")

def preprocess_tweet(text):
    """Clean and preprocess tweet text"""
    # Remove URLs
    text = re.sub(r'https?://\S+|www\.\S+', '', text)
    # Remove mentions
    text = re.sub(r'@\s?\w+', '', text)
    # Remove hashtags symbol
    text = re.sub(r'#(\w+)', r'\1', text)
    # Normalize whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    # Lowercase and tokenize
    doc = nlp(text.lower())
    tokens = [token.text for token in doc]
    # Lemmatize
    doc = nlp(" ".join(tokens))
    lemmas = [token.lemma_ for token in doc]
    return " ".join(lemmas)

@app.route('/predict', methods=['POST'])
def predict_sentiment():
    """Predict sentiment for input tweet"""
    try:
        data = request.get_json()
        tweet = data.get('tweet', '')
        
        if not tweet:
            return jsonify({'error': 'No tweet provided'}), 400
        
        # Preprocess
        processed_tweet = preprocess_tweet(tweet)
        
        # Vectorize
        tweet_vector = vectorizer.transform([processed_tweet])
        
        # Predict
        prediction = model.predict(tweet_vector)[0]
        probability = model.predict_proba(tweet_vector)[0]
        
        confidence = float(max(probability))
        
        return jsonify({
            'original_tweet': tweet,
            'sentiment': prediction,
            'confidence': confidence
        })
    
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health_check():
    return jsonify({'status': 'healthy', 'model': 'loaded'})

if __name__ == '__main__':
    app.run(debug=True, port=5000)
