# AgriGuard AI

**AI-powered agriculture & climate resilience web app** — a real-time bridge between raw field conditions and expert agronomic guidance.

Built for hackathon demos. Upload a crop leaf photo, pick your crop and location, and get disease diagnosis combined with live weather-aware treatment advice in **English** or **Telugu**.

---

## Features

- **Leaf Image Analysis** — Upload crop photos; AI/heuristic disease detection
- **Live Weather** — OpenWeatherMap current + 3-day forecast
- **Smart Advisory** — Immediate actions, treatment, warnings, best spray window
- **Health Score** — 0–100 crop health/risk composite score
- **Bilingual** — English + Telugu advisory output
- **Scan History** — SQLite persistence of past analyses
- **Demo Mode** — Full hackathon demo without API keys

---

## Quick Start

### 1. Prerequisites

- Python 3.10 or higher
- pip

### 2. Navigate to project

```bash
cd c:\Users\dell\sai.py
```

### 3. Create virtual environment (recommended)

```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/Mac
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Configure environment

```bash
# Windows
copy .env.example .env

# Linux/Mac
cp .env.example .env
```

For **hackathon demo** (no API key needed), keep `DEMO_MODE=true` in `.env`.

For **live weather**, set:

```
DEMO_MODE=false
OPENWEATHER_API_KEY=your_key_from_openweathermap.org
```

### 6. Run the app

```bash
streamlit run app.py
```

Open **http://localhost:8501** in your browser.

---

## Project Structure

```
├── app.py                 # Streamlit UI (main entry point)
├── config.py              # Settings, crops, env loading
├── disease_detection.py   # ML/mock disease detector (replaceable)
├── weather.py             # OpenWeatherMap integration
├── advisory.py            # Advisory generation (EN + TE)
├── database.py            # SQLite scan history
├── requirements.txt
├── .env.example
├── README.md
├── data/                  # Auto-created: SQLite DB
└── models/                # Place trained .h5 model here (optional)
```

---

## Usage Guide

1. **Upload** a clear close-up photo of a crop leaf (JPG/PNG).
2. **Select** crop type (Tomato, Rice, Wheat, etc.).
3. **Enter location** — Indian state, city name, or lat/lon coordinates.
4. Click **Analyze Crop Health**.
5. Review weather, diagnosis, health score, and advisory.

Toggle **Demo Mode** in the sidebar for presentations without an API key.

Switch **Advisory Language** to Telugu for localized farmer guidance.

---

## Replacing Mock Detector with Real ML

1. Train or obtain a Keras `.h5` crop disease model.
2. Place it at `models/crop_disease_model.h5`.
3. Set in `.env`:
   ```
   USE_MOCK_DETECTOR=false
   MODEL_PATH=models/crop_disease_model.h5
   ```
4. Uncomment `tensorflow` in `requirements.txt` and reinstall.

---

## License

MIT — free for hackathon and educational use.
