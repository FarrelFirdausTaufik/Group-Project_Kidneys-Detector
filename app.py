from flask import Flask, request, jsonify
from flask_cors import CORS
import tensorflow as tf
import numpy as np
from PIL import Image
import io
import os

app = Flask(__name__)
CORS(app)  # Enable CORS for web requests

# Global variable to store the loaded model
model = None

def load_model():
    """Load your Keras model"""
    global model
    try:
        # 🔥 UPDATE THIS PATH TO YOUR MODEL FILE 🔥
        model_path = 'kidaimodel.keras'  # Change this to your model file name
        
        if not os.path.exists(model_path):
            print(f"❌ Model file not found: {model_path}")
            print("📍 Current directory:", os.getcwd())
            print("📂 Files in current directory:", os.listdir('.'))
            return False
            
        model = tf.keras.models.load_model(model_path)
        print("✅ Model loaded successfully!")
        print(f"📊 Model input shape: {model.input_shape}")
        print(f"🎯 Model output shape: {model.output_shape}")
        return True
        
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return False

def preprocess_image(image):
    """
    Preprocess image for your CNN model:
    - Convert to grayscale
    - Resize to 180x180  
    - Normalize to 0-1
    - Add batch and channel dimensions
    """
    # Convert to grayscale
    if image.mode != 'L':
        image = image.convert('L')
    
    # Resize to 180x180 (your model's input size)
    image = image.resize((180, 180))
    
    # Convert to numpy array
    img_array = np.array(image)
    
    # Normalize pixel values to 0-1
    img_array = img_array.astype('float32') / 255.0
    
    # Add batch dimension and channel dimension: (1, 180, 180, 1)
    img_array = np.expand_dims(img_array, axis=0)  # Batch dimension
    img_array = np.expand_dims(img_array, axis=-1)  # Channel dimension
    
    print(f"🔄 Preprocessed image shape: {img_array.shape}")
    return img_array

@app.route('/api/predict', methods=['POST'])
def predict():
    """Main prediction endpoint"""
    try:
        if model is None:
            return jsonify({'error': 'Model not loaded. Check server logs.'}), 500
        
        # Check if image file is present
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No image file selected'}), 400
        
        print(f"📸 Processing image: {file.filename}")
        
        # Read and preprocess image
        image = Image.open(io.BytesIO(file.read()))
        processed_image = preprocess_image(image)
        
        # Make prediction
        predictions = model.predict(processed_image)
        print(f"🔮 Raw predictions: {predictions[0]}")
        
        # 🔥 UPDATE THESE CLASS NAMES TO MATCH YOUR MODEL 🔥
        class_names = ['Cyst', 'Normal', 'Stone', 'Tumor']
        
        # Convert predictions to results format
        results = []
        for i, confidence in enumerate(predictions[0]):
            results.append({
                'label': class_names[i],
                'confidence': float(confidence)
            })
        
        # Sort by confidence (highest first)
        results.sort(key=lambda x: x['confidence'], reverse=True)
        
        print(f"📊 Results: {results}")
        return jsonify(results)
        
    except Exception as e:
        print(f"❌ Error during prediction: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health_check():
    """Check if server and model are working"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'message': 'Flask backend is running!'
    })

@app.route('/')
def home():
    """Simple home page"""
    return """
    <h1>🧠 CNN Model Backend</h1>
    <p>✅ Flask server is running!</p>
    <p>📡 API endpoints:</p>
    <ul>
        <li><code>/api/predict</code> - POST: Upload image for prediction</li>
        <li><code>/health</code> - GET: Check server status</li>
    </ul>
    """

if __name__ == '__main__':
    print("🚀 Starting Flask server for CNN model...")
    print("=" * 50)
    
    # Load the model on startup
    if load_model():
        print("🎉 Server ready to accept predictions!")
    else:
        print("⚠️  Server starting but model failed to load")
        print("📝 Make sure your model file path is correct")
    
    print("=" * 50)
    print("🌐 Server will run on: http://localhost:5000")
    print("🔍 Test health check: http://localhost:5000/health")
    print("🔄 Press Ctrl+C to stop the server")
    print("=" * 50)
    
    # Run the Flask server
    app.run(debug=True, host='0.0.0.0', port=5000)