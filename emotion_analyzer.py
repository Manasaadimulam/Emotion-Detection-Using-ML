import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.preprocessing import LabelEncoder
import pickle
import os

def analyze_dataset():
    try:
        # Load the dataset
        df = pd.read_csv('media/tweet_emotions.csv')
        
        # Print unique emotions and their counts
        print("\nEmotions in the dataset:")
        print(df['Emotion'].value_counts())
        
        # Convert emotions to numerical labels
        le = LabelEncoder()
        df['label'] = le.fit_transform(df['Emotion'])
        
        # Print the mapping
        print("\nEmotion to index mapping:")
        for emotion in sorted(df['Emotion'].unique()):
            idx = le.transform([emotion])[0]
            print(f"{emotion}: {idx}")
        
        # Print some sample texts
        print("\nSample texts for each emotion:")
        for emotion in df['Emotion'].unique():
            sample = df[df['Emotion'] == emotion]['text'].iloc[0]
            print(f"\n{emotion}:")
            print(sample[:100])
            
    except Exception as e:
        print(f"Error in analysis: {e}")

def train_emotion_model():
    try:
        # Load the dataset
        df = pd.read_csv('media/tweet_emotions.csv')
        
        # Convert emotions to numerical labels
        le = LabelEncoder()
        df['label'] = le.fit_transform(df['Emotion'])
        
        # Save the label encoder for prediction
        with open('media/label_encoder.pkl', 'wb') as f:
            pickle.dump(le, f)
        
        # Split features and target
        X = df['text']
        y = df['label']
        
        # Create TF-IDF vectorizer
        vectorizer = TfidfVectorizer(max_features=5000, stop_words='english')
        X = vectorizer.fit_transform(X)
        
        # Save the vectorizer for prediction
        with open('media/vectorizer.pkl', 'wb') as f:
            pickle.dump(vectorizer, f)
        
        # Calculate class weights
        class_counts = df['Emotion'].value_counts()
        total_samples = len(df)
        class_weights = {le.transform([emotion])[0]: total_samples/(len(class_counts) * count) 
                        for emotion, count in class_counts.items()}
        
        # Train the model with class weights
        model = MultinomialNB(class_prior=[1.0/len(class_counts)] * len(class_counts))
        model.fit(X, y)
        
        # Save the trained model
        with open('media/emotion_model.pkl', 'wb') as f:
            pickle.dump(model, f)
            
        print("Model trained successfully!")
        
    except Exception as e:
        print(f"Error in training: {e}")

def predict_emotion(text):
    try:
        # Load the saved components
        with open('media/emotion_model.pkl', 'rb') as f:
            model = pickle.load(f)
        with open('media/vectorizer.pkl', 'rb') as f:
            vectorizer = pickle.load(f)
        with open('media/label_encoder.pkl', 'rb') as f:
            le = pickle.load(f)
        
        # Transform input text
        text_vectorized = vectorizer.transform([text])
        
        # Predict
        prediction = model.predict(text_vectorized)
        
        # Convert numerical prediction back to emotion label
        emotion = le.inverse_transform(prediction)[0]
        print(f"\nPredicted emotion: {emotion}")
        
        # Get the index for the template
        emotion_index = le.transform([emotion])[0]
        print(f"Emotion index: {emotion_index}")
        
        return str(emotion_index)
        
    except Exception as e:
        print(f"Error in prediction: {e}")
        return "Error in prediction"

if __name__ == "__main__":
    print("Analyzing dataset...")
    analyze_dataset()
    
    print("\nChecking if model needs training...")
    if not os.path.exists('media/emotion_model.pkl'):
        print("Training new model...")
        train_emotion_model()
