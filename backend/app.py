from flask import Flask, request, jsonify
from flask_cors import CORS
from torchvision import transforms, models
import torch
import torch.nn as nn
from PIL import Image
import io
import os
import json

app = Flask(__name__)
CORS(app)


def get_transforms(img_size: int = 128):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])


def load_model():
    here = os.path.dirname(__file__)
    model_dir = os.path.join(here, 'model')
    classes_path = os.path.join(model_dir, 'classes.json')
    model_path = os.path.join(model_dir, 'model.pth')

    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"Model not found at {model_path}. Train first by running backend/train.py"
        )

    if not os.path.isfile(classes_path):
        import pandas as pd
        labels_csv = os.path.join(here, 'labels', 'labels.csv')
        df = pd.read_csv(labels_csv)
        classes = sorted(df['breed'].unique().tolist())
    else:
        with open(classes_path, 'r', encoding='utf-8') as f:
            classes = json.load(f)

    num_classes = len(classes)
    model = models.mobilenet_v3_small(weights=None)
    model.classifier[3] = nn.Linear(in_features=1024, out_features=num_classes)
    state = torch.load(model_path, map_location='cpu')
    model.load_state_dict(state, strict=True)
    model.eval()
    return model, classes


TRANSFORM = get_transforms(128)
MODEL, CLASSES = load_model()


@app.route('/health', methods=['GET'])
def health():
    return jsonify(status='ok', classes=len(CLASSES))


@app.route('/predict', methods=['POST'])
def predict():
    if 'file' not in request.files:
        return jsonify(error='No image file part named "file"'), 400

    file = request.files['file']
    if file.filename == '':
        return jsonify(error='Empty filename'), 400

    image_bytes = file.read()
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    tensor = TRANSFORM(image).unsqueeze(0)

    with torch.no_grad():
        outputs = MODEL(tensor)
        probs = torch.softmax(outputs, dim=1).squeeze(0)
        topk = torch.topk(probs, k=min(3, probs.shape[0]))
        top_indices = topk.indices.tolist()
        top_scores = [float(p) for p in topk.values.tolist()]

    preds = [{'breed': CLASSES[i], 'probability': s}
             for i, s in zip(top_indices, top_scores)]
    return jsonify(predictions=preds)


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=False)