
from pathlib import Path
from functools import lru_cache

import torch
from PIL import Image

from src.models.resnet18 import create_model
from src.data.breakhis_dataset import SUBTYPES, create_transform


ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "resnet18_baseline.pth"
DEVICE = torch.device("cpu")

BENIGN_SUBTYPES = {
    "adenosis",
    "fibroadenoma",
    "phyllodes_tumor",
    "tubular_adenoma",
}


@lru_cache(maxsize=1)
def load_model():
    """Load the trained baseline ResNet-18 model."""

    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = create_model().to(DEVICE)

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True,
    )

    model.load_state_dict(state_dict)
    model.eval()

    return model


def predict_image(image: Image.Image):
    """Generate subtype predictions for an input image."""

    model = load_model()
    transform = create_transform()

    image = image.convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.inference_mode():
        outputs = model(image_tensor)
        probabilities = torch.softmax(outputs, dim=1)[0]

    predicted_index = probabilities.argmax().item()
    predicted_subtype = SUBTYPES[predicted_index]

    category = (
        "Benign"
        if predicted_subtype in BENIGN_SUBTYPES
        else "Malignant"
    )

    return {
        "subtype": predicted_subtype,
        "category": category,
        "probability": probabilities[predicted_index].item(),
        "probabilities": {
            subtype: probabilities[index].item()
            for index, subtype in enumerate(SUBTYPES)
        },
    }
