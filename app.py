import os
import pickle
import numpy as np
from flask import Flask, request, render_template
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image
from PIL import Image
import matplotlib.pyplot as plt 

# Initialize Flask app
app = Flask(__name__)

# Load your trained model
with open('braintumormodel', 'rb') as f:
    model = pickle.load(f)

model.save("braintumormodel.keras")

from tensorflow.keras.models import load_model

model = load_model("braintumormodel.keras")


# Set the upload folder
UPLOAD_FOLDER = 'static/upload'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Ensure upload folder exists
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# Allowed file extensions
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# Function to check file extension
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

# Route to the homepage
@app.route('/')
def index():
    return render_template('index.html')

# Route to handle the image upload and prediction
@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return 'No file part'

    file = request.files['file']

    if file.filename == '':
        return 'No selected file'

    if file and allowed_file(file.filename):
        # Save the uploaded image
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], file.filename)
        file.save(filepath)

        # Load and preprocess the image
        img = image.load_img(filepath, target_size=(128, 128))
        img_array = image.img_to_array(img) / 255.0  # Normalize

        # Add batch dimension (1, 128, 128, 3)
        img_array = np.expand_dims(img_array, axis=0)

        # Debugging: Check image shape
        print(f"Image shape before prediction: {img_array.shape}")

        # Make prediction
        prediction = model.predict(img_array)
        print(f"Prediction output: {prediction}")

        # Interpret the result
        class_names = ['NoTumor', 'Tumor']
        result = class_names[np.argmax(prediction)]
        confidence = prediction[0][np.argmax(prediction)]  # Get confidence score

        print(f"Result: {result}, Confidence: {confidence:.4f}")

        return render_template('index.html', result=result, confidence=confidence, img_url=filepath)

    return 'Invalid file format'


if __name__ == '__main__':
    app.run(debug=True)
