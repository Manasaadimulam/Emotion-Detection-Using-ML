from ast import alias
from concurrent.futures import process
from django.shortcuts import render

# Create your views here.
from django.shortcuts import render, HttpResponse
from django.contrib import messages

import Text_Based_Emotion_Detection

from .forms import UserRegistrationForm
from .models import UserRegistrationModel
from django.conf import settings
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib.ticker as plticker
import datetime as dt
from sklearn import preprocessing, metrics
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.linear_model import LinearRegression
from sklearn import metrics
from sklearn.metrics import classification_report


# Create your views here.

def UserRegisterActions(request):
    if request.method == 'POST':
        form = UserRegistrationForm(request.POST)
        if form.is_valid():
            print('Data is Valid')
            form.save()
            messages.success(request, 'You have been successfully registered')
            form = UserRegistrationForm()
            return render(request, 'UserRegistrations.html', {'form': form})
        else:
            messages.success(request, 'Email or Mobile Already Existed')
            print("Invalid form")
    else:
        form = UserRegistrationForm()
    return render(request, 'UserRegistrations.html', {'form': form})

def UserLoginCheck(request):
    if request.method == "POST":
        loginid = request.POST.get('loginid')
        pswd = request.POST.get('pswd')
        print("Login ID = ", loginid, ' Password = ', pswd)
        try:
            check = UserRegistrationModel.objects.get(
                loginid=loginid, password=pswd)
            status = check.status
            print('Status is = ', status)
            if status == "activated":
                request.session['id'] = check.id
                request.session['loggeduser'] = check.name
                request.session['loginid'] = loginid
                request.session['email'] = check.email
                print("User id At", check.id, status)
                return render(request, 'users/UserHomePage.html', {})
            else:
                messages.success(request, 'Your Account Not at activated')
                return render(request, 'UserLogin.html')
        except Exception as e:
            print('Exception is ', str(e))
            pass
        messages.success(request, 'Invalid Login id and password')
    return render(request, 'UserLogin.html', {})



def UserHome(request):
    return render(request, 'users/UserHomePage.html', {})

def DatasetView(request):
    path = settings.MEDIA_ROOT + "//" + 'balanced_data.csv'
    df = pd.read_csv(path)
    df = df.to_html
    return render(request, 'users/viewdataset.html', {'data': df})

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
path = settings.MEDIA_ROOT + "//" + 'tweet_emotions.csv'
df = pd.read_csv(path)
value_counts = df['Emotion'].value_counts()
# print(value_counts)
# import matplotlib.pyplot as plt
# # Plotting the bar plot
# value_counts.plot(kind='bar')
# # Adding labels and title
# plt.xlabel('Categories')
# plt.ylabel('Counts')
# plt.title('Value Counts of Your Column')
# # Displaying the plot
# plt.show()
# Split the dataset into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(df['text'], df['Emotion'], test_size=0.2, random_state=42)
# Vectorize the tweets using TF-IDF
tfidf_vectorizer = TfidfVectorizer(max_features=10000)
X_train_tfidf = tfidf_vectorizer.fit_transform(X_train)
X_test_tfidf = tfidf_vectorizer.transform(X_test)
# Train a Naive Bayes classifier
nb_classifier = MultinomialNB()
nb_classifier.fit(X_train_tfidf, y_train)

def training(request):  
    # Create figure for value counts
    plt.figure(figsize=(12, 6))
    value_counts.plot(kind='bar')
    plt.xlabel('Emotions')
    plt.ylabel('Number of Samples')
    plt.title('Distribution of Emotions in Dataset')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    
    # Save the plot to a file in the media directory
    plt.savefig('media/emotion_distribution.png')
    plt.close()

    # Get model predictions and metrics
    predictions = nb_classifier.predict(X_test_tfidf)
    accuracy = accuracy_score(y_test, predictions)
    print(f"Accuracy: {accuracy:.2f}")      
    nb = classification_report(y_test, predictions, output_dict=True)
    nb = pd.DataFrame(nb).transpose()    
    nb = pd.DataFrame(nb)
    
    # Calculate percentage for each emotion
    emotion_percentages = (value_counts / len(df) * 100).round(2)
    emotion_counts = [{'emotion': emotion, 'count': count, 'percentage': percentage} 
                     for emotion, count, percentage in 
                     zip(value_counts.index, value_counts.values, emotion_percentages.values)]
    
    return render(request, "users/training.html", {
        'nb': nb.to_html,
        'acc': accuracy,
        'emotion_counts': emotion_counts,
        'plot_path': '/media/emotion_distribution.png'
    })
    
'''
a classification label, with possible values including 
sadness (0), joy (1), love (2), anger (3), fear (4). happy(5).
'''

def prediction(request):
    if request.method == 'POST':
        try:
            single_tweet = request.POST.get('tweets')
            print(f"Predicting emotion for: {single_tweet}")
            
            # Import emotion_analyzer locally to ensure Django path is set up
            import sys
            import os
            project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
            if project_root not in sys.path:
                sys.path.append(project_root)
            
            from emotion_analyzer import predict_emotion
            prediction = predict_emotion(single_tweet)
            print(f"Predicted emotion index: {prediction}")
            
            return render(request, 'users/predictForm.html', {'output': prediction})
        except Exception as e:
            print(f"Error in prediction view: {e}")
            return render(request, 'users/predictForm.html', {'output': 'Error: Could not predict emotion'})
    return render(request, 'users/predictForm.html', {})