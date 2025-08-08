from flask import Flask, request, jsonify
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.image import img_to_array, load_img
import numpy as np
from io import BytesIO
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

model = load_model('model.keras')
EMOTIONS = ['Angry', 'Disgust', 'Fear', 'Happy', 'Sad', 'Surprise', 'Neutral']

def preprocess_image(image):
    image = image.resize((48, 48))
    image = image.convert('L')
    image = img_to_array(image) / 255.0
    image = np.expand_dims(image, axis=0)
    return image

@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    try:
        image = load_img(BytesIO(file.read()), target_size=(48, 48))
        processed_image = preprocess_image(image)
        prediction = model.predict(processed_image)
        predicted_emotion = EMOTIONS[np.argmax(prediction[0])]
        return jsonify({'emotion': predicted_emotion})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True)