"""AgriGuard AI — module integration tests (run: python test_modules.py)."""

from __future__ import annotations

import sys
from io import BytesIO

import numpy as np
from PIL import Image


def _make_test_image(color=(34, 139, 34)) -> Image.Image:
    arr = np.zeros((256, 256, 3), dtype=np.uint8)
    arr[:, :] = color
    # Add some brown spots
    arr[80:120, 80:120] = (139, 90, 43)
    return Image.fromarray(arr)


def test_config():
    import config

    assert config.APP_NAME == "AgriGuard AI"
    assert len(config.CROP_TYPES) >= 5
    print("[OK] config")


def test_database():
    import database

    database.init_db()
    scan_id = database.save_scan(
        crop_type="Tomato",
        location="Test Farm",
        latitude=17.38,
        longitude=78.48,
        disease_name="Early Blight",
        confidence=0.82,
        health_score=58.0,
        weather_summary="Humid",
        advisory={"summary": "test"},
        language="en",
        demo_mode=True,
    )
    assert scan_id > 0
    scans = database.get_recent_scans(1)
    assert len(scans) >= 1
    print("[OK] database")


def test_weather_demo():
    from weather import get_demo_weather, get_weather_for_location

    w = get_demo_weather("Hyderabad", 17.38, 78.48)
    assert w.is_demo is True
    assert w.temperature_c > 0

    w2 = get_weather_for_location("Telangana", force_demo=True)
    assert w2.is_demo is True
    print("[OK] weather (demo)")


def test_disease_detection():
    from disease_detection import compute_health_score, detect_disease

    img = _make_test_image()
    result = detect_disease(img, "Tomato", force_mock=True)
    assert result.disease
    assert 0 < result.confidence <= 1.0
    score = compute_health_score(result, "moderate")
    assert 5 <= score <= 100
    print(f"[OK] disease_detection -> {result.disease} ({result.confidence:.0%}), score={score}")


def test_advisory():
    from advisory import generate_advisory
    from disease_detection import detect_disease
    from weather import get_demo_weather

    img = _make_test_image()
    detection = detect_disease(img, "Rice", force_mock=True)
    weather = get_demo_weather("Telangana", 17.38, 78.48)
    from disease_detection import compute_health_score

    score = compute_health_score(detection, weather.risk_level)
    adv_en = generate_advisory(detection, weather, "Rice", score, language="en")
    adv_te = generate_advisory(detection, weather, "Rice", score, language="te")

    assert adv_en.immediate_actions
    assert adv_te.immediate_actions
    assert adv_en.language == "en"
    assert adv_te.language == "te"
    print("[OK] advisory (en + te)")


def test_imports():
    import importlib
    import py_compile
    from pathlib import Path

    for name in ("config", "database", "weather", "disease_detection", "advisory"):
        importlib.import_module(name)

    py_compile.compile(str(Path(__file__).with_name("app.py")), doraise=True)
    print("[OK] module imports + app.py syntax")


def main():
    tests = [
        test_config,
        test_database,
        test_weather_demo,
        test_disease_detection,
        test_advisory,
        test_imports,
    ]
    failed = 0
    for test in tests:
        try:
            test()
        except Exception as exc:
            print(f"[FAIL] {test.__name__}: {exc}")
            failed += 1

    if failed:
        print(f"\n{failed} test(s) failed.")
        sys.exit(1)
    print("\nAll tests passed.")


if __name__ == "__main__":
    main()
