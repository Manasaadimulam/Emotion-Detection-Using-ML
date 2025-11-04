import pandas as pd

def analyze_tweet_emotions(file_path):
    try:
        print(f"\nAnalyzing {file_path}:")
        # Read just the first few rows to understand the structure
        df = pd.read_csv(file_path, nrows=5)
        print("\nColumns in the dataset:", df.columns.tolist())
        
        # Now read the full dataset
        df = pd.read_csv(file_path)
        print("\nTotal rows:", len(df))
        
        # Check for emotion column names
        emotion_columns = [col for col in df.columns if col.lower() in ['sentiment', 'emotion', 'label', 'class']]
        if emotion_columns:
            emotion_col = emotion_columns[0]
            emotions = df[emotion_col].value_counts()
            print(f"\nEmotions and their counts (column: {emotion_col}):")
            print(emotions)
            
            print("\nSample text for each emotion:")
            text_col = 'text' if 'text' in df.columns else 'content' if 'content' in df.columns else df.columns[0]
            for emotion in df[emotion_col].unique():
                sample = df[df[emotion_col] == emotion][text_col].iloc[0]
                print(f"\n{emotion}:")
                print(sample[:100])
    except Exception as e:
        print(f"Error: {e}")

if __name__ == "__main__":
    analyze_tweet_emotions('media/tweet_emotions.csv')
