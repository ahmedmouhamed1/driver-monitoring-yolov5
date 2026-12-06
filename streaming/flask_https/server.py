from flask import Flask, request, send_from_directory
import os
from datetime import datetime

app = Flask(__name__, static_folder='.')

UPLOAD_FOLDER = os.environ.get('FRAMES_DIR', 'to_test')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

@app.route('/')
def index():
    return send_from_directory('.', 'index.html')

@app.route('/upload', methods=['POST'])
def upload_frame():
    if 'image' not in request.files:
        return 'No image file', 1000

    image = request.files['image']
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    save_path = os.path.join(UPLOAD_FOLDER, f'frame_{timestamp}.jpg')
    image.save(save_path)
    print(f"✅ Saved frame: {save_path}")
    return 'OK', 200

if __name__ == '__main__':
    app.run(
        host=os.environ.get('HOST', '0.0.0.0'),
        port=5000,
        ssl_context=(os.environ['TLS_CERT'], os.environ['TLS_KEY'])
    )
