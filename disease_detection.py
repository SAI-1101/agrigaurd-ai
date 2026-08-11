"""AgriGuard AI — crop disease detection with replaceable ML backend."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image

from config import CONFIDENCE_THRESHOLD, MODEL_PATH, USE_MOCK_DETECTOR

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Disease knowledge base (used by mock detector and advisory cross-reference)
# ---------------------------------------------------------------------------
DISEASE_CATALOG: dict[str, dict[str, Any]] = {
    "Healthy": {
        "severity": 0,
        "symptoms": "Uniform green colour, no spots or wilting",
        "crop_affinity": ["Tomato", "Rice", "Wheat", "Maize (Corn)", "Cotton", "Potato", "Chilli", "Groundnut", "Sugarcane", "Soybean"],
    },
    "Early Blight": {
        "severity": 3,
        "symptoms": "Dark concentric rings on lower leaves, yellow halo",
        "crop_affinity": ["Tomato", "Potato"],
    },
    "Late Blight": {
        "severity": 5,
        "symptoms": "Water-soaked lesions, white mould on underside in humid weather",
        "crop_affinity": ["Tomato", "Potato"],
    },
    "Leaf Spot": {
        "severity": 2,
        "symptoms": "Small brown/black circular spots on leaves",
        "crop_affinity": ["Tomato", "Rice", "Groundnut", "Soybean"],
    },
    "Bacterial Spot": {
        "severity": 3,
        "symptoms": "Small greasy dark spots, often with yellow margin",
        "crop_affinity": ["Tomato", "Chilli", "Cotton"],
    },
    "Powdery Mildew": {
        "severity": 3,
        "symptoms": "White powdery coating on upper leaf surface",
        "crop_affinity": ["Wheat", "Chilli", "Groundnut", "Soybean"],
    },
    "Rust": {
        "severity": 4,
        "symptoms": "Orange-brown pustules on leaf surface",
        "crop_affinity": ["Wheat", "Maize (Corn)", "Sugarcane"],
    },
    "Leaf Curl Virus": {
        "severity": 4,
        "symptoms": "Upward curling, puckering, stunted growth",
        "crop_affinity": ["Tomato", "Chilli", "Cotton"],
    },
    "Brown Spot (Rice)": {
        "severity": 3,
        "symptoms": "Oval brown lesions with grey centre on rice leaves",
        "crop_affinity": ["Rice"],
    },
    "Sheath Blight": {
        "severity": 4,
        "symptoms": "Oval greenish-grey lesions on rice sheaths",
        "crop_affinity": ["Rice"],
    },
    "Anthracnose": {
        "severity": 3,
        "symptoms": "Sunken dark lesions, may cause fruit rot",
        "crop_affinity": ["Chilli", "Soybean", "Groundnut"],
    },
    "Nutrient Deficiency (Chlorosis)": {
        "severity": 2,
        "symptoms": "Yellowing between veins, pale new growth",
        "crop_affinity": ["Tomato", "Rice", "Wheat", "Maize (Corn)", "Cotton", "Potato", "Chilli", "Groundnut", "Sugarcane", "Soybean"],
    },
}


@dataclass
class DetectionResult:
    """Structured output from disease detection pipeline."""

    disease: str
    confidence: float
    is_healthy: bool
    severity: int  # 0–5
    symptoms: str
    all_predictions: list[tuple[str, float]]
    detector_mode: str  # "ml" | "mock" | "opencv_heuristic"
    image_quality: str  # "good" | "fair" | "poor"
    notes: str = ""


def _assess_image_quality(image: Image.Image) -> str:
    """Quick blur/brightness check using OpenCV."""
    try:
        gray = cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2GRAY)
        lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        mean_brightness = gray.mean()
        if lap_var < 50 or mean_brightness < 40 or mean_brightness > 230:
            return "poor"
        if lap_var < 120:
            return "fair"
        return "good"
    except Exception:
        return "fair"


def _load_ml_model():
    """Attempt to load a Keras/TensorFlow model. Returns None if unavailable."""
    path = Path(MODEL_PATH)
    if not path.exists():
        return None
    try:
        import tensorflow as tf  # noqa: PLC0415 — optional dependency

        model = tf.keras.models.load_model(str(path))
        logger.info("Loaded ML model from %s", path)
        return model
    except Exception as exc:
        logger.warning("Could not load ML model: %s", exc)
        return None


def _predict_with_ml(model, image: Image.Image, crop_type: str) -> DetectionResult | None:
    """Run inference with a trained Keras model (replaceable interface)."""
    try:
        img = image.convert("RGB").resize((224, 224))
        arr = np.array(img, dtype=np.float32) / 255.0
        arr = np.expand_dims(arr, axis=0)

        preds = model.predict(arr, verbose=0)[0]
        class_names = getattr(model, "class_names", list(DISEASE_CATALOG.keys()))
        ranked = sorted(
            zip(class_names, preds),
            key=lambda x: x[1],
            reverse=True,
        )
        top_disease, top_conf = ranked[0]
        info = DISEASE_CATALOG.get(top_disease, {"severity": 2, "symptoms": "See agronomist"})
        quality = _assess_image_quality(image)

        return DetectionResult(
            disease=top_disease,
            confidence=float(top_conf),
            is_healthy=top_disease == "Healthy" and top_conf >= CONFIDENCE_THRESHOLD,
            severity=int(info.get("severity", 2)),
            symptoms=str(info.get("symptoms", "")),
            all_predictions=[(d, float(c)) for d, c in ranked[:5]],
            detector_mode="ml",
            image_quality=quality,
            notes="Prediction from trained ML model.",
        )
    except Exception as exc:
        logger.warning("ML inference failed: %s", exc)
        return None


def _opencv_heuristic(image: Image.Image, crop_type: str) -> DetectionResult:
    """
    Lightweight colour/texture heuristic when no ML model is present.
    Uses image statistics — deterministic but not a substitute for real ML.
    """
    rgb = np.array(image.convert("RGB"))
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

    mean_hue = hsv[:, :, 0].mean()
    mean_sat = hsv[:, :, 1].mean()
    mean_val = hsv[:, :, 2].mean()
    green_ratio = ((hsv[:, :, 0] > 25) & (hsv[:, :, 0] < 90) & (hsv[:, :, 1] > 40)).mean()
    brown_ratio = ((hsv[:, :, 0] > 5) & (hsv[:, :, 0] < 25) & (hsv[:, :, 2] < 140)).mean()
    white_ratio = ((hsv[:, :, 1] < 30) & (hsv[:, :, 2] > 180)).mean()

    # Crop-specific candidate diseases
    candidates = [
        d for d, info in DISEASE_CATALOG.items()
        if crop_type in info.get("crop_affinity", [])
    ] or list(DISEASE_CATALOG.keys())

    if green_ratio > 0.55 and brown_ratio < 0.08 and white_ratio < 0.05:
        disease = "Healthy"
        confidence = min(0.92, 0.65 + green_ratio * 0.3)
    elif white_ratio > 0.12:
        disease = "Powdery Mildew" if "Powdery Mildew" in candidates else "Leaf Spot"
        confidence = 0.68 + white_ratio * 0.2
    elif brown_ratio > 0.15:
        if crop_type == "Rice" and "Brown Spot (Rice)" in candidates:
            disease = "Brown Spot (Rice)"
        elif crop_type in ("Tomato", "Potato"):
            disease = "Early Blight"
        else:
            disease = "Leaf Spot"
        confidence = 0.62 + brown_ratio * 0.25
    elif mean_sat < 50 and mean_val > 120:
        disease = "Nutrient Deficiency (Chlorosis)"
        confidence = 0.60
    elif mean_hue < 30:
        disease = "Rust" if "Rust" in candidates else "Anthracnose"
        confidence = 0.58
    else:
        disease = "Leaf Spot" if "Leaf Spot" in candidates else candidates[0]
        confidence = 0.55

    confidence = min(0.89, confidence)
    info = DISEASE_CATALOG.get(disease, {"severity": 2, "symptoms": ""})
    quality = _assess_image_quality(image)

    ranked = [(disease, confidence)]
    for alt in candidates:
        if alt != disease:
            ranked.append((alt, max(0.05, confidence - 0.15 - hash(alt) % 10 / 100)))

    return DetectionResult(
        disease=disease,
        confidence=confidence,
        is_healthy=disease == "Healthy",
        severity=int(info.get("severity", 2)),
        symptoms=str(info.get("symptoms", "")),
        all_predictions=sorted(ranked, key=lambda x: x[1], reverse=True)[:5],
        detector_mode="opencv_heuristic",
        image_quality=quality,
        notes="Heuristic analysis (no trained model). Replace with ML model for production accuracy.",
    )


def _mock_detection(image: Image.Image, crop_type: str) -> DetectionResult:
    """
    Deterministic mock based on image hash — useful for repeatable demos.
    """
    img_bytes = np.array(image.convert("RGB")).tobytes()
    digest = hashlib.md5(img_bytes[:50000]).hexdigest()
    seed = int(digest[:8], 16)

    crop_diseases = [
        d for d, info in DISEASE_CATALOG.items()
        if crop_type in info.get("crop_affinity", []) and d != "Healthy"
    ]
    if not crop_diseases:
        crop_diseases = [d for d in DISEASE_CATALOG if d != "Healthy"]

    # ~30% chance of healthy in mock
    if seed % 10 < 3:
        disease = "Healthy"
        confidence = 0.78 + (seed % 15) / 100
    else:
        disease = crop_diseases[seed % len(crop_diseases)]
        confidence = 0.62 + (seed % 28) / 100

    info = DISEASE_CATALOG.get(disease, {"severity": 2, "symptoms": ""})
    quality = _assess_image_quality(image)

    ranked = [(disease, confidence)]
    for i, alt in enumerate(crop_diseases[:4]):
        if alt != disease:
            ranked.append((alt, max(0.08, confidence - 0.12 - i * 0.05)))

    return DetectionResult(
        disease=disease,
        confidence=min(0.94, confidence),
        is_healthy=disease == "Healthy",
        severity=int(info.get("severity", 0 if disease == "Healthy" else 2)),
        symptoms=str(info.get("symptoms", "")),
        all_predictions=sorted(ranked, key=lambda x: x[1], reverse=True)[:5],
        detector_mode="mock",
        image_quality=quality,
        notes="Demo mock detector — upload different images for varied results.",
    )


# Singleton model cache
_ml_model = None
_ml_model_checked = False


def detect_disease(
    image: Image.Image,
    crop_type: str,
    force_mock: bool = False,
) -> DetectionResult:
    """
    Main detection entry point.

    Priority:
    1. Trained ML model (if available and not forced mock)
    2. OpenCV heuristic (if USE_MOCK_DETECTOR=false but no model)
    3. Hash-based mock (default for hackathon demo)
    """
    global _ml_model, _ml_model_checked

    if image is None:
        raise ValueError("No image provided for disease detection.")

    if not force_mock and not USE_MOCK_DETECTOR:
        if not _ml_model_checked:
            _ml_model = _load_ml_model()
            _ml_model_checked = True
        if _ml_model is not None:
            result = _predict_with_ml(_ml_model, image, crop_type)
            if result is not None:
                return result
        return _opencv_heuristic(image, crop_type)

    if not force_mock:
        if not _ml_model_checked:
            _ml_model = _load_ml_model()
            _ml_model_checked = True
        if _ml_model is not None:
            result = _predict_with_ml(_ml_model, image, crop_type)
            if result is not None:
                return result

    if USE_MOCK_DETECTOR or force_mock:
        return _mock_detection(image, crop_type)

    return _opencv_heuristic(image, crop_type)


def compute_health_score(detection: DetectionResult, weather_risk_level: str) -> float:
    """
    Composite crop health / risk score (0–100, higher = healthier).
    """
    base = 100.0
    base -= detection.severity * 12
    base -= (1 - min(detection.confidence, 1.0)) * 10

    if not detection.is_healthy:
        base -= 8

    weather_penalty = {"low": 0, "moderate": 8, "high": 18}.get(weather_risk_level, 5)
    base -= weather_penalty

    if detection.image_quality == "poor":
        base -= 10
    elif detection.image_quality == "fair":
        base -= 4

    return max(5.0, min(100.0, round(base, 1)))
