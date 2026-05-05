import os
import numpy as np
import cv2
from urllib.parse import quote_plus
from tensorflow.keras.models import load_model
from flask import Flask, request, jsonify, render_template

app = Flask(__name__, template_folder='templates', static_folder='static')

# Load model once at startup
MODEL_PATHS = [
    os.path.join(os.path.dirname(os.path.abspath(__file__)), 'best_emotion_model.keras'),
    os.path.join(os.path.dirname(os.path.abspath(__file__)), 'emotion_model_final.keras')
]
model = None
for path in MODEL_PATHS:
    if os.path.exists(path):
        model = load_model(path)
        break
if model is None:
    raise FileNotFoundError('No emotion model found. Ensure .keras model files exist.')

emotion_labels = ['angry', 'disgust', 'fear', 'happy', 'neutral', 'sad', 'surprise']

PLAYLISTS = {
    'happy': [
        'Happy Hits',
        'Mood Booster',
        "Feelin' Good",
        'Good Vibes',
        'Feel-Good Indie Rock'
    ],
    'sad': [
        'Sad Songs',
        'Life Sucks',
        'Rainy Day',
        'Melancholia',
        'Lo-Fi Beats'
    ],
    'neutral': [
        'Chill Hits',
        'Lo-Fi Beats',
        'Focus Flow',
        'Deep Focus',
        'Coffeehouse'
    ],
    'angry': [
        'Beast Mode',
        'Rock Hard',
        'Metalcore',
        'Hardstyle Bangers',
        'Power Workout'
    ],
    'fear': [
        'Calm Down',
        'Stress Relief',
        'Peaceful Piano',
        'Ambient Chill',
        'Deep Sleep'
    ],
    'disgust': [
        'Detox & Unwind',
        'Calm Vibes',
        'Acoustic Chill',
        'Peaceful Piano',
        'Chillout Lounge'
    ],
    'surprise': [
        'New Music Friday',
        'Pop Rising',
        'Fresh Finds',
        'Discover New Music',
        'Release Radar'
    ]
}

def recommend_playlists(emotion: str, top_n: int = 5):
    names = PLAYLISTS.get(emotion.lower(), [])[:top_n]
    recs = []
    for name in names:
        query = quote_plus(name)
        recs.append({
            'name': name,
            'spotify': f'https://open.spotify.com/search/{query}',
            'youtube_music': f'https://music.youtube.com/search?q={query}'
        })
    return recs

def read_image_from_bytes(file_bytes: bytes):
    np_arr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    return img

def predict_emotion(img):
    if img is None:
        return None, None
    resized = cv2.resize(img, (48, 48))
    arr = np.expand_dims(resized / 255.0, axis=0)
    pred = model.predict(arr)
    idx = int(np.argmax(pred))
    emotion = emotion_labels[idx]
    confidence = float(np.max(pred) * 100.0)
    return emotion, confidence

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'No image uploaded'}), 400
    file = request.files['image']
    data = file.read()
    img = read_image_from_bytes(data)
    emotion, confidence = predict_emotion(img)
    if emotion is None:
        return jsonify({'error': 'Invalid image'}), 400
    playlists = recommend_playlists(emotion, top_n=5)
    return jsonify({
        'emotion': emotion,
        'confidence': round(confidence, 2),
        'playlists': playlists
    })

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)