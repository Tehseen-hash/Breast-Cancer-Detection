"""
Flask Web Application — Breast Cancer Detection & Diet Recommendation System
(PyTorch inference backend)
"""

import os
import uuid
import io
import json
from pathlib import Path
import numpy as np
from flask import Flask, render_template, request, jsonify
from PIL import Image

# ──────────────────────────────────────────────
# App Setup
# ──────────────────────────────────────────────
BASE_DIR   = Path(__file__).parent
MODELS_DIR = BASE_DIR / "models"
UPLOAD_DIR = BASE_DIR / "static" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16 MB

# ──────────────────────────────────────────────
# Model loading (lazy, singleton)
# ──────────────────────────────────────────────
_binary_model = None
_stage_model  = None
_num_stage_classes = 4
_device       = None

IMG_SIZE    = 224
STAGE_NAMES = ["Stage I", "Stage II", "Stage III", "Stage IV"]
ALLOWED_EXT = {'png', 'jpg', 'jpeg', 'bmp', 'tiff', 'tif'}


def _get_device():
    import torch
    # Limit threads to prevent PaaS (like PythonAnywhere) from killing the process due to thread/memory limits
    torch.set_num_threads(1)
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _build_model(num_classes, device):
    import torch.nn as nn
    from torchvision import models
    from torchvision.models import MobileNet_V2_Weights
    m = models.mobilenet_v2(weights=None)
    in_f = m.classifier[1].in_features
    m.classifier = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(in_f, 256),
        nn.ReLU(),
        nn.BatchNorm1d(256),
        nn.Dropout(0.3),
        nn.Linear(256, num_classes)
    )
    return m.to(device)


def get_models():
    global _binary_model, _stage_model, _num_stage_classes, _device
    import torch

    if _device is None:
        _device = _get_device()

    binary_path = MODELS_DIR / "binary_model.pt"
    stage_path  = MODELS_DIR / "stage_model.pt"

    if _binary_model is None and binary_path.exists():
        print("[INFO] Loading binary model...")
        ckpt = torch.load(str(binary_path), map_location=_device, weights_only=False)
        _binary_model = _build_model(ckpt['num_classes'], _device)
        _binary_model.load_state_dict(ckpt['state_dict'])
        _binary_model.eval()
        print("[INFO] Binary model ready ✓")

    if _stage_model is None and stage_path.exists():
        print("[INFO] Loading stage model...")
        ckpt = torch.load(str(stage_path), map_location=_device, weights_only=False)
        _num_stage_classes = ckpt['num_classes']
        _stage_model = _build_model(_num_stage_classes, _device)
        _stage_model.load_state_dict(ckpt['state_dict'])
        _stage_model.eval()
        print("[INFO] Stage model ready ✓")

    return _binary_model, _stage_model


def preprocess_image(image_bytes):
    """Load and preprocess image for PyTorch model inference."""
    import torch
    from torchvision import transforms

    preprocess = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    img = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    tensor = preprocess(img).unsqueeze(0)
    return tensor


def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXT


# ──────────────────────────────────────────────
# Routes
# ──────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    import torch
    from diet_recommender import get_diet_plan

    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image file provided'}), 400

        file = request.files['image']
        if not file.filename or not allowed_file(file.filename):
            return jsonify({'error': 'Invalid or unsupported file type'}), 400

        image_bytes = file.read()

        # Save upload
        ext      = file.filename.rsplit('.', 1)[1].lower()
        filename = f"{uuid.uuid4().hex}.{ext}"
        with open(UPLOAD_DIR / filename, 'wb') as f:
            f.write(image_bytes)

        binary_model, stage_model = get_models()

        if binary_model is None:
            return demo_prediction(filename)

        device = _get_device()
        img_tensor = preprocess_image(image_bytes).to(device)

        # ── Binary prediction
        with torch.no_grad():
            binary_out   = binary_model(img_tensor)                    # (1, 2)
            binary_probs = torch.softmax(binary_out, dim=1)[0]         # [p_benign, p_malignant]

        p_benign    = float(binary_probs[0])
        p_malignant = float(binary_probs[1])
        is_malignant = p_malignant >= 0.5
        classification = "Malignant" if is_malignant else "Benign"
        confidence = round((p_malignant if is_malignant else p_benign) * 100, 1)

        result = {
            'classification':   classification,
            'confidence':       confidence,
            'is_malignant':     is_malignant,
            'image_path':       f'/static/uploads/{filename}',
            'benign_prob':      round(p_benign * 100, 1),
            'malignant_prob':   round(p_malignant * 100, 1),
            'stage':            None,
            'stage_confidence': None,
            'all_stage_probs':  None,
            'diet':             None,
        }

        # ── Stage prediction (malignant only)
        if is_malignant and stage_model is not None:
            with torch.no_grad():
                stage_out   = stage_model(img_tensor)
                stage_probs = torch.softmax(stage_out, dim=1)[0]

            stage_idx  = int(torch.argmax(stage_probs).item())
            stage_conf = float(stage_probs[stage_idx]) * 100
            stage_name = STAGE_NAMES[stage_idx] if stage_idx < len(STAGE_NAMES) else "Stage II"

            all_probs = [round(float(p) * 100, 1) for p in stage_probs]

            result['stage']            = stage_name
            result['stage_confidence'] = round(stage_conf, 1)
            result['stage_index']      = stage_idx
            result['all_stage_probs']  = all_probs

            diet = get_diet_plan(stage_name)
            result['diet'] = _format_diet(diet)

        return jsonify(result)
    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({'error': f"Internal server error: {str(e)}"}), 500


def _format_diet(diet):
    return {
        'stage':       diet['stage_label'],
        'theme':       diet['theme'],
        'description': diet['description'],
        'color':       diet['color'],
        'breakfast':   {'title': diet['breakfast']['title'], 'items': diet['breakfast']['items']},
        'lunch':       {'title': diet['lunch']['title'],     'items': diet['lunch']['items']},
        'dinner':      {'title': diet['dinner']['title'],    'items': diet['dinner']['items']},
        'snacks':      diet['snacks'],
        'supplements': diet['supplements'],
        'avoid':       diet['avoid'],
        'hydration':   diet['hydration'],
    }


def demo_prediction(filename):
    """Demo results when model is not yet trained."""
    from diet_recommender import get_diet_plan
    diet = get_diet_plan("Stage II")
    return jsonify({
        'classification':   'Malignant',
        'confidence':       91.4,
        'is_malignant':     True,
        'image_path':       f'/static/uploads/{filename}',
        'benign_prob':      8.6,
        'malignant_prob':   91.4,
        'stage':            'Stage II',
        'stage_confidence': 85.7,
        'stage_index':      1,
        'all_stage_probs':  [8.2, 85.7, 5.1, 1.0],
        'demo_mode':        True,
        'diet':             _format_diet(diet),
    })


@app.route('/health')
def health():
    binary_ready = (MODELS_DIR / "binary_model.pt").exists()
    stage_ready  = (MODELS_DIR / "stage_model.pt").exists()
    return jsonify({
        'status':             'ok',
        'binary_model_ready': binary_ready,
        'stage_model_ready':  stage_ready,
    })


# ──────────────────────────────────────────────
if __name__ == '__main__':
    print("\n" + "="*60)
    print("  BreastAI Diagnostics — Flask Server (PyTorch backend)")
    print("="*60)
    print(f"  Upload dir : {UPLOAD_DIR}")
    print(f"  Models dir : {MODELS_DIR}")
    br = (MODELS_DIR / "binary_model.pt").exists()
    sr = (MODELS_DIR / "stage_model.pt").exists()
    print(f"  Binary model: {'[READY]' if br else '[NOT TRAINED] run: python train.py'}")
    print(f"  Stage  model: {'[READY]' if sr else '[NOT TRAINED] run: python train.py'}")
    print(f"\n  Open in browser: http://localhost:5000\n")
    app.run(debug=True, host='0.0.0.0', port=5000)
