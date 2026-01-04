import io
import os
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from PIL import Image, ImageOps, ImageChops
import numpy as np
import torch

# make `src` importable
sys.path.insert(0, str(Path(__file__).parent / 'src'))
from train import SimpleCNN

MODEL_PATH = os.environ.get('MODEL_PATH', 'models/model.pth')

app = Flask(__name__)

# load model once at startup
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = SimpleCNN()
if Path(MODEL_PATH).exists():
    ckpt = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])
model.to(device)
model.eval()


def preprocess_image(data_bytes: bytes):
    # MNIST-like preprocessing:
    # 1) convert to grayscale
    # 2) invert if background is light
    # 3) trim to bounding box of the stroke
    # 4) resize to fit in 20x20 while keeping aspect
    # 5) paste centered into 28x28 and shift to center-of-mass
    img = Image.open(io.BytesIO(data_bytes)).convert('L')

    arr = np.array(img).astype(np.float32)
    # invert if background is white (canvas default)
    if arr.mean() > 127:
        arr = 255.0 - arr
    # threshold small noise
    arr = arr.clip(0, 255)

    # find bounding box of non-background pixels
    mask = arr > 10
    if not mask.any():
        # empty drawing -> return zeros
        blank = np.zeros((1, 1, 28, 28), dtype=np.float32)
        return torch.from_numpy(blank).to(device)

    ys, xs = np.where(mask)
    minx, maxx = xs.min(), xs.max()
    miny, maxy = ys.min(), ys.max()
    cropped = Image.fromarray(arr[miny:maxy+1, minx:maxx+1].astype(np.uint8))

    # resize to fit into 20x20 box while keeping aspect
    w, h = cropped.size
    if w > h:
        new_w = 20
        new_h = int(round((20.0 * h) / w))
    else:
        new_h = 20
        new_w = int(round((20.0 * w) / h))
    resized = cropped.resize((new_w, new_h), Image.LANCZOS)

    # paste into 28x28 center
    new_img = Image.new('L', (28, 28), color=0)
    x_off = (28 - new_w) // 2
    y_off = (28 - new_h) // 2
    new_img.paste(resized, (x_off, y_off))

    arr28 = np.array(new_img).astype(np.float32)

    # compute center of mass and shift to center
    total = arr28.sum()
    if total > 0:
        coords = np.indices((28, 28))
        cy = (coords[0] * arr28).sum() / total
        cx = (coords[1] * arr28).sum() / total
        shiftx = int(np.round(14 - cx))
        shifty = int(np.round(14 - cy))
        new_img = Image.fromarray(arr28.astype(np.uint8))
        new_img = ImageChops.offset(new_img, shiftx, shifty)
        arr28 = np.array(new_img).astype(np.float32)

    arr28 = arr28 / 255.0
    tensor = torch.from_numpy(arr28).unsqueeze(0).unsqueeze(0).to(device)
    return tensor


@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        payload = request.get_json(force=True)
        data_url = payload.get('image')
        if not data_url:
            return jsonify({'error': 'no image provided'}), 400
        # strip header
        header, b64 = data_url.split(',', 1)
        data = io.BytesIO()
        data.write(__import__('base64').b64decode(b64))
        tensor = preprocess_image(data.getvalue())
        with torch.no_grad():
            out = model(tensor)
            probs = torch.softmax(out, dim=1).cpu().numpy()[0]
            label = int(probs.argmax())
        top3 = [{'label': int(i), 'prob': float(p)} for i, p in enumerate(probs)]
        return jsonify({'label': label, 'probs': top3})
    except Exception as e:
        app.logger.exception('Error in /predict')
        return jsonify({'error': str(e)}), 500


if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
