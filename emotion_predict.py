import cv2
import numpy as np
from tensorflow.keras.models import load_model
from urllib.parse import quote_plus

# Load trained model
model = load_model("best_emotion_model.keras")

# Emotion labels
emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

PLAYLISTS = {
    'happy': [
        'Happy Hits',
        'Mood Booster',
        "Feelin' Good",
        'Good Vibes',
        'Feel-Good Indie Rock',
        'Sunshine Songs',
        'Summer Vibes',
        'Upbeat Pop',
        'Have a Great Day!',
        'Happy Beats',
    ],
    'sad': [
        'Sad Songs',
        'Life Sucks',
        'Rainy Day',
        'Melancholia',
        'Lo-Fi Beats',
        'deep sadness', 'alone again', 'broken hearts', 'piano in the dark', 'crying on the floor'
    ],
    'neutral': [
        'Chill Hits',
        'Lo-Fi Beats',
        'Focus Flow',
        'Deep Focus',
        'Coffeehouse',
        'evening acoustic', 'instrumental study', 'chillout lounge', 'work from home', 'peaceful ambience'
    ],
    'angry': [
        'Beast Mode',
        'Rock Hard',
        'Metalcore',
        'Hardstyle Bangers',
        'Power Workout',
        'rage mode', 'heavy metal classics', 'adrenaline rush', 'workout motivation', 'rock anthems'
    ],
    'fear': [
        'Calm Down',
        'Stress Relief',
        'Peaceful Piano',
        'Ambient Chill',
        'Deep Sleep',
        'calm vibes', 'relax & unwind', 'mindful meditation', 'soothing guitar', 'serenity now'
    ],
    'disgust': [
        'Detox & Unwind',
        'Calm Vibes',
        'Acoustic Chill',
        'Peaceful Piano',
        'Chillout Lounge',
        'cleanse your mind', 'minimalism & calm', 'serotonin boost', 'pure focus', 'sunday reset'
    ],
    'surprise': [
        'New Music Friday',
        'Pop Rising',
        'Fresh Finds',
        'Discover New Music',
        'Release Radar',
        'viral hits', 'unexpected indie', 'hidden gems', 'what’s next', 'offbeat discoveries'
    ]
}

def recommend_playlists(emotion: str, top_n: int = 5):
    key = emotion.lower()
    names = PLAYLISTS.get(key, [])[:top_n]
    recs = []
    for name in names:
        query = quote_plus(name)
        recs.append({
            'name': name,
            'spotify': f'https://open.spotify.com/search/{query}',
            'youtube_music': f'https://music.youtube.com/search?q={query}'
        })
    return recs

# Ask user for image path
image_path = input("Enter image path: ")

# Load and preprocess the image
img = cv2.imread(image_path)
if img is None:
    print("Error: Image not found!")
    exit()

img_resized = cv2.resize(img, (48, 48))
img_array = np.expand_dims(img_resized / 255.0, axis=0)

# Prediction
pred = model.predict(img_array)
emotion = emotion_labels[np.argmax(pred)]
confidence = np.max(pred) * 100

print(f"Predicted Emotion: {emotion} ({confidence:.2f}% confidence)")

# Recommend playlists
recommendations = recommend_playlists(emotion, top_n=5)
if recommendations:
    print("\nRecommended playlists (open in browser):")
    for i, rec in enumerate(recommendations, start=1):
        print(f"  {i}. {rec['name']}")
        print(f"     Spotify: {rec['spotify']}")
        print(f"     YouTube Music: {rec['youtube_music']}")
else:
    print("\nNo playlist recommendations available for this emotion.")

# Display image with label
cv2.putText(img, f'{emotion} ({confidence:.1f}%)', (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)
cv2.imshow('Emotion Detection', img)
cv2.waitKey(0)
cv2.destroyAllWindows()
