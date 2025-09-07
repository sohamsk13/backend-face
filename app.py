import face_recognition
import numpy as np
from flask import Flask, request, jsonify
from flask_cors import CORS
import base64
from io import BytesIO
from PIL import Image
from pymongo import MongoClient
from datetime import datetime
import os

app = Flask(__name__)
CORS(app)

# MongoDB setup
MONGO_URI = os.environ.get("MONGO_URI")
client = MongoClient(MONGO_URI)
db = client.get_default_database()
users = db["users"]

def image_to_encoding(image_data):
    """Convert base64 image to face encoding"""
    try:
        # Strip header if exists
        if "," in image_data:
            image_data = image_data.split(",")[1]

        # Decode base64
        image_bytes = base64.b64decode(image_data)
        image = Image.open(BytesIO(image_bytes))
        image = np.array(image)

        # Get encodings
        encodings = face_recognition.face_encodings(image)
        if not encodings:
            return None
        return encodings[0].tolist()  # store as list in MongoDB
    except Exception as e:
        print("Encoding error:", str(e))
        return None

@app.route('/register', methods=['POST'])
def register():
    """Register a user's face embedding in MongoDB"""
    data = request.json
    user_id = data.get("user_id")
    image_data = data.get("image")

    if not user_id or not image_data:
        return jsonify({"success": False, "error": "Missing user_id or image"}), 400

    encoding = image_to_encoding(image_data)
    if encoding is None:
        return jsonify({"success": False, "error": "No face detected"}), 400

    # Store embedding in MongoDB
    users.update_one(
        {"mobile": user_id},
        {"$set": {
            "face_embedding": encoding,
            "face_registered": True,
            "updated_at": datetime.utcnow()
        }},
        upsert=True
    )

    return jsonify({"success": True, "message": "Face registered successfully"})

@app.route('/verify', methods=['POST'])
def verify():
    """Verify a user's face embedding against stored embedding"""
    data = request.json
    user_id = data.get("user_id")
    image_data = data.get("image")

    if not user_id or not image_data:
        return jsonify({"success": False, "error": "Missing user_id or image"}), 400

    user = users.find_one({"mobile": user_id})
    if not user or "face_embedding" not in user:
        return jsonify({"success": False, "verified": False, "error": "No registered face for this user"}), 404

    new_encoding = image_to_encoding(image_data)
    if new_encoding is None:
        return jsonify({"success": False, "verified": False, "error": "No face detected"}), 400

    known_encoding = np.array(user["face_embedding"])
    new_encoding = np.array(new_encoding)

    # Calculate distance
    distance = face_recognition.face_distance([known_encoding], new_encoding)[0]
    confidence = 1 - distance  # higher = better match

    verified = distance < 0.6  # threshold

    return jsonify({
        "success": True,
        "verified": bool(verified),
        "user_id": user_id,
        "confidence": round(float(confidence), 3),
        "distance": round(float(distance), 3)
    })

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok", "service": "face_recognition_api"})

if __name__ == '__main__':
    app.run(host="0.0.0.0", port=5000, debug=True)
