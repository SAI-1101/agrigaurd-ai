"""AgriGuard AI — advisory generation combining disease + weather intelligence."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from config import CONFIDENCE_THRESHOLD
from disease_detection import DetectionResult
from weather import WeatherData

# ---------------------------------------------------------------------------
# Bilingual content templates
# ---------------------------------------------------------------------------
TREATMENT_GUIDANCE: dict[str, dict[str, Any]] = {
    "Healthy": {
        "en": {
            "immediate_actions": [
                "Continue regular monitoring every 3–4 days",
                "Maintain balanced irrigation — avoid waterlogging",
                "Apply recommended NPK dose for current growth stage",
            ],
            "treatment": [
                "No chemical treatment required",
                "Optional: foliar micronutrient spray if soil test suggests deficiency",
            ],
            "avoid": [
                "Do not over-irrigate during humid periods",
                "Avoid unnecessary pesticide sprays — increases resistance risk",
            ],
        },
        "te": {
            "immediate_actions": [
                "ప్రతి 3–4 రోజులకు పంటను పర్యవేక్షించండి",
                "సమతుల్య నీటిపారుదల కొనసాగించండి — నీటి నిల్వకు అవకాశం ఇవ్వవద్దు",
                "ప్రస్తుత పెరుగుదల దశకు సిఫార్సు చేసిన NPK మోతాదు వేయండి",
            ],
            "treatment": [
                "రసాయనik చికిత్స అవసరం లేదు",
                "మట్టి పరీక్ష ఆధారంగా సూక్ష్మ పోషకాల foliar spray చేయవచ్చు",
            ],
            "avoid": [
                "తేమ అధికంగా ఉన్నప్పుడు అతిగా నీరు పెట్టవద్దు",
                "అవసరం లేని pesticide spray చేయవద్దు",
            ],
        },
    },
    "Early Blight": {
        "en": {
            "immediate_actions": [
                "Remove and destroy infected lower leaves immediately",
                "Improve air circulation by proper plant spacing",
                "Switch to drip irrigation — keep foliage dry",
            ],
            "treatment": [
                "Apply Mancozeb 75% WP @ 2.5 g/L or Chlorothalonil @ 2 g/L",
                "Spray Copper Oxychloride 50% WP @ 3 g/L as preventive",
                "Repeat spray at 10–14 day intervals; max 3 sprays",
            ],
            "avoid": [
                "Do NOT spray during rain or when leaves are wet",
                "Do not use the same fungicide class repeatedly",
                "Avoid overhead irrigation until disease is controlled",
            ],
        },
        "te": {
            "immediate_actions": [
                "అనారోగ్య క్రింది ఆకులను వెంటనే తొలగించి నాశనం చేయండి",
                "మొక్కల మధ్య దూరం పెంచి గాలి ప్రవహం మెరుగుపరచండి",
                "drip irrigationకు మారండి — ఆకులు తడిగా ఉండకుండా చూడండి",
            ],
            "treatment": [
                "Mancozeb 75% WP @ 2.5 g/L లేదా Chlorothalonil @ 2 g/L spray చేయండి",
                "నివారణకు Copper Oxychloride 50% WP @ 3 g/L",
                "10–14 రోజుల విరామంతో повтор spray; గరిష్ట 3 sprays",
            ],
            "avoid": [
                "వర్షం లేదా ఆకులు తడిగా ఉన్నప్పుడు spray చేయవద్దు",
                "ఒకే రకమైన fungicide ను మళ్లీ మళ్లీ ఉపయోగించవద్దు",
                "రోగం నియంత్రణ వరకు overhead irrigation చేయవద్దు",
            ],
        },
    },
    "Late Blight": {
        "en": {
            "immediate_actions": [
                "URGENT: Isolate affected plants and remove severely infected foliage",
                "Stop overhead irrigation immediately",
                "Alert neighbouring farmers — late blight spreads rapidly in humid weather",
            ],
            "treatment": [
                "Apply Metalaxyl-M + Mancozeb @ label dose within 24 hours",
                "Follow with Cymoxanil or Dimethomorph alternation",
                "Contact local KVK/agriculture officer for severe outbreaks",
            ],
            "avoid": [
                "Do NOT delay treatment — late blight can destroy crop in days",
                "Do not compost infected plant material",
                "Avoid working in the field when foliage is wet",
            ],
        },
        "te": {
            "immediate_actions": [
                "అత్యవసరం: ప్రభavit అనారోగ్య మొక్కలను వేరు చేసి తీవ్రంగా అనారోగ్య ఆకులు తొలగించండి",
                "overhead irrigation వెంటనే ఆపండి",
                "పొరుగు రైతులకు తెలియజేయండి — తేమలో late blight వేగంగా spreading",
            ],
            "treatment": [
                "24 గంటల内 Metalaxyl-M + Mancozeb label dose spray",
                "Cymoxanil లేదా Dimethomorph rotation",
                "తీవ్ర outbreakకు స్థానిక KVK/agriculture officerను సంప్రదించండి",
            ],
            "avoid": [
                "చికిత్సను ఆలస్యం చేయవద్దు — late blight రోజుల్లో పంట నాశనం",
                "అనారోగ్య plant material compost చేయవద్దు",
                "ఆకులు తడిగా ఉన్నప్పుడు పొలంలో పని చేయవద్దు",
            ],
        },
    },
    "Leaf Spot": {
        "en": {
            "immediate_actions": [
                "Remove leaves with advanced spotting",
                "Avoid leaf wetness — irrigate at root zone only",
                "Scout adjacent rows for early spread",
            ],
            "treatment": [
                "Spray Carbendazim 50% WP @ 1 g/L or Hexaconazole @ 1 ml/L",
                "Add sticker/spreader for better coverage",
                "Second spray after 12 days if humidity remains high",
            ],
            "avoid": [
                "Do not spray in peak afternoon heat (> 35°C)",
                "Do not exceed recommended pesticide dosage",
            ],
        },
        "te": {
            "immediate_actions": [
                "తీవ్ర spots ఉన్న ఆకులు తొలగించండి",
                "ఆకులు తడవకుండా — root zoneలో మాత్రమే నీరు",
                "ప్రముఖ rowsలో spread కోసం scouting",
            ],
            "treatment": [
                "Carbendazim 50% WP @ 1 g/L లేదా Hexaconazole @ 1 ml/L",
                "మంచి coverageకు sticker/spreader జోడించండి",
                "తేమ అధికంగా ఉంటే 12 రోజుల తర్వాత రెండవ spray",
            ],
            "avoid": [
                "మధ్యాహ్న అత్యధిక వేడి (> 35°C) లో spray చేయవద్దు",
                "సిఫార్సు pesticide మోతాదు మించవద్దు",
            ],
        },
    },
    "Powdery Mildew": {
        "en": {
            "immediate_actions": [
                "Increase spacing and prune overcrowded branches",
                "Avoid excess nitrogen fertilization",
                "Monitor daily — spreads fast in dry-warm days with cool nights",
            ],
            "treatment": [
                "Spray Wettable Sulphur 80% WP @ 2.5 g/L or Potassium bicarbonate @ 5 g/L",
                "Neem oil 3% as organic alternative",
                "Apply early morning for best effect",
            ],
            "avoid": [
                "Do not apply sulphur when temperature exceeds 35°C",
                "Do not mix sulphur with oil-based products",
            ],
        },
        "te": {
            "immediate_actions": [
                "spacing పెంచి overcrowded branches prune చేయండి",
                "అతిగా nitrogen fertilizer వేయవద్దు",
                "ప్రతిరోజు పర్యవేక్షణ — dry-warm days + cool nightsలో వేగంగా spreading",
            ],
            "treatment": [
                "Wettable Sulphur 80% WP @ 2.5 g/L లేదా Potassium bicarbonate @ 5 g/L",
                "organic alternative: Neem oil 3%",
                "ఉత్తమ effectకు early morning apply",
            ],
            "avoid": [
                "35°C మించిన tempలో sulphur apply చేయవద్దు",
                "sulphurను oil-based productsతో mix చేయవద్దు",
            ],
        },
    },
    "Rust": {
        "en": {
            "immediate_actions": [
                "Remove heavily pustule-covered leaves",
                "Use resistant varieties for next season",
                "Ensure potassium-rich nutrition to strengthen cell walls",
            ],
            "treatment": [
                "Propiconazole 25% EC @ 1 ml/L or Tebuconazole @ 1 ml/L",
                "Spray at first sign of pustules",
                "Two sprays at 15-day interval",
            ],
            "avoid": [
                "Do not irrigate late evening — prolongs leaf wetness",
                "Do not leave crop residue in field after harvest",
            ],
        },
        "te": {
            "immediate_actions": [
                "pustulesతో heavily covered ఆకులు తొలగించండి",
                "తదుపరి season resistant varieties use",
                "cell walls strengthenకు potassium-rich nutrition",
            ],
            "treatment": [
                "Propiconazole 25% EC @ 1 ml/L లేదా Tebuconazole @ 1 ml/L",
                "pustules మొదట కనిపించిన వెంట spray",
                "15 రోజుల intervalలో రెండు sprays",
            ],
            "avoid": [
                "సాయంత్రం late irrigation చేయవద్దు",
                "harvest తర్వాత crop residue పొలంలో వదలవద్దు",
            ],
        },
    },
    "Leaf Curl Virus": {
        "en": {
            "immediate_actions": [
                "Remove and destroy virus-infected plants immediately",
                "Control whitefly vector with yellow sticky traps",
                "Use virus-free seedlings for replanting",
            ],
            "treatment": [
                "No direct cure for viral diseases — focus on vector control",
                "Imidacloprid 17.8% SL @ 0.3 ml/L for whitefly management",
                "Spray neem-based products every 5–7 days",
            ],
            "avoid": [
                "Do not reuse tools on healthy plants without disinfection",
                "Do not attempt fungicide treatment — ineffective for viruses",
                "Avoid planting near heavily infected fields",
            ],
        },
        "te": {
            "immediate_actions": [
                "virus-infected మొక్కలను వెంటనే తొలగించి నాశనం చేయండి",
                "whitefly vector control: yellow sticky traps",
                "replantingకు virus-free seedlings",
            ],
            "treatment": [
                "viral diseasesకు direct cure లేదు — vector controlపై focus",
                "whitefly: Imidacloprid 17.8% SL @ 0.3 ml/L",
                "prati 5–7 rojula neem-based products spray",
            ],
            "avoid": [
                "healthy plantsపై tools disinfection లేకుండా reuse చేయవద్దు",
                "fungicide treatment ప్రయత్నించవద్దు — virusesకు ineffective",
                "heavily infected fields పక్కన planting avoid",
            ],
        },
    },
    "Brown Spot (Rice)": {
        "en": {
            "immediate_actions": [
                "Ensure adequate potassium and silicon fertilization",
                "Maintain 5–7 cm water level in paddy field",
                "Remove weed hosts around field borders",
            ],
            "treatment": [
                "Carbendazim 50% WP @ 1 g/L or Tricyclazole 75% WP @ 0.6 g/L",
                "Seed treatment with fungicide for next crop",
            ],
            "avoid": [
                "Do not use excessive nitrogen — worsens disease",
                "Do not drain field completely during tillering",
            ],
        },
        "te": {
            "immediate_actions": [
                "potassium, silicon fertilization సరిపడా ensure",
                "paddy fieldలో 5–7 cm water level maintain",
                "field borders weed hosts remove",
            ],
            "treatment": [
                "Carbendazim 50% WP @ 1 g/L లేదా Tricyclazole 75% WP @ 0.6 g/L",
                "తదుపరి crop seed treatment fungicideతో",
            ],
            "avoid": [
                "అతిగా nitrogen use చేయవద్దు — disease worsen",
                "tillering సమయంలో field completely drain చేయవద్దు",
            ],
        },
    },
    "Nutrient Deficiency (Chlorosis)": {
        "en": {
            "immediate_actions": [
                "Collect soil sample for lab testing",
                "Apply foliar spray of micronutrients (Zn, Fe, Mg)",
                "Check pH — nutrient uptake affected below pH 5.5 or above 8.0",
            ],
            "treatment": [
                "Zinc Sulphate 21% @ 5 g/L foliar spray",
                "Apply well-decomposed FYM or compost",
                "Correct pH with lime or gypsum as needed",
            ],
            "avoid": [
                "Do not apply excess nitrogen without soil test",
                "Do not confuse nutrient deficiency with viral disease",
            ],
        },
        "te": {
            "immediate_actions": [
                "soil sample lab testingకు collect",
                "micronutrients (Zn, Fe, Mg) foliar spray",
                "pH check — pH 5.5 కంటే తక్కువ లేదా 8.0 మించిన uptake affected",
            ],
            "treatment": [
                "Zinc Sulphate 21% @ 5 g/L foliar spray",
                "well-decomposed FYM/compost apply",
                "lime/gypsumతో pH correct",
            ],
            "avoid": [
                "soil test లేకుండా excess nitrogen apply చేయవద్దు",
                "nutrient deficiencyను viral diseaseగా confuse చేయవద్దు",
            ],
        },
    },
    "Anthracnose": {
        "en": {
            "immediate_actions": [
                "Remove infected fruits and leaves from the field",
                "Avoid overhead irrigation to reduce spore spread",
                "Ensure proper field drainage",
            ],
            "treatment": [
                "Spray Mancozeb 75% WP @ 2.5 g/L or Azoxystrobin @ 1 ml/L",
                "Apply at first sign of lesions; repeat after 10 days",
            ],
            "avoid": [
                "Do not harvest wet fruit — spreads spores",
                "Do not store infected produce with healthy produce",
            ],
        },
        "te": {
            "immediate_actions": [
                "అనారోగ్య fruits/leaves పొలం నుండి తొలగించండి",
                "spore spread తగ్గించడానికి overhead irrigation avoid",
                "field drainage సరిగా ensure",
            ],
            "treatment": [
                "Mancozeb 75% WP @ 2.5 g/L లేదా Azoxystrobin @ 1 ml/L",
                "lesions మొదట కనిపించిన వెంట apply; 10 రోజుల తర్వాత repeat",
            ],
            "avoid": [
                "తడి fruit harvest చేయవద్దు — spores spread",
                "healthy produceతో infected produce store చేయవద్దు",
            ],
        },
    },
    "Bacterial Spot": {
        "en": {
            "immediate_actions": [
                "Remove severely spotted leaves and destroy away from field",
                "Disinfect pruning tools with 10% bleach solution",
                "Use drip irrigation only",
            ],
            "treatment": [
                "Spray Copper Hydroxide @ 2.5 g/L or Streptocycline @ 0.5 g/L",
                "Apply Pseudomonas fluorescens bio-agent @ 10 g/L as preventive",
            ],
            "avoid": [
                "Do not work in field when plants are wet",
                "Do not use infected seed for next season",
            ],
        },
        "te": {
            "immediate_actions": [
                "తీవ్ర spotted leaves తొలగించి పొలం దూరంగా destroy",
                "pruning tools 10% bleach solutionతో disinfect",
                "drip irrigation మాత్రమే use",
            ],
            "treatment": [
                "Copper Hydroxide @ 2.5 g/L లేదా Streptocycline @ 0.5 g/L",
                "preventive: Pseudomonas fluorescens @ 10 g/L",
            ],
            "avoid": [
                "మొక్కలు తడిగా ఉన్నప్పుడు పొలంలో పని చేయవద్దు",
                "తదుపరి season infected seed use చేయవద్దు",
            ],
        },
    },
    "Sheath Blight": {
        "en": {
            "immediate_actions": [
                "Drain excess water — maintain shallow water layer only",
                "Remove heavily infected tillers",
                "Apply potash to strengthen plant resistance",
            ],
            "treatment": [
                "Spray Validamycin 3% L @ 2.5 ml/L or Hexaconazole @ 1 ml/L",
                "Direct spray to lower stem and sheath region",
            ],
            "avoid": [
                "Do not use excessive nitrogen fertilizer",
                "Do not transplant at very high density",
            ],
        },
        "te": {
            "immediate_actions": [
                "excess water drain — shallow water layer maintain",
                "heavily infected tillers remove",
                "plant resistance strengthenకు potash apply",
            ],
            "treatment": [
                "Validamycin 3% L @ 2.5 ml/L లేదా Hexaconazole @ 1 ml/L",
                "lower stem/sheath regionకు direct spray",
            ],
            "avoid": [
                "excessive nitrogen fertilizer use చేయవద్దు",
                "very high density transplant చేయవద్దు",
            ],
        },
    },
}

# Fallback for diseases without explicit templates
_DEFAULT_KEY = "Leaf Spot"


@dataclass
class Advisory:
    """Complete farmer advisory package."""

    whats_wrong: str
    disease: str
    confidence: float
    confidence_label: str
    immediate_actions: list[str]
    treatment: list[str]
    avoid: list[str]
    weather_risks: list[str]
    weather_risk_level: str
    best_time_to_act: str
    health_score: float
    health_label: str
    summary: str
    warnings: list[str] = field(default_factory=list)
    language: str = "en"


def _confidence_label(confidence: float, lang: str) -> str:
    if confidence >= 0.85:
        return "Very High" if lang == "en" else "చాలా అధికం"
    if confidence >= 0.70:
        return "High" if lang == "en" else "అధికం"
    if confidence >= 0.55:
        return "Moderate" if lang == "en" else "మధ్యస్థం"
    return "Low — verify with expert" if lang == "en" else "తక్కువ — నిపుణుడిని సంప్రదించండి"


def _health_label(score: float, lang: str) -> str:
    if score >= 80:
        return "Excellent" if lang == "en" else "అద్భుతం"
    if score >= 65:
        return "Good" if lang == "en" else "మంచి"
    if score >= 45:
        return "Moderate Risk" if lang == "en" else "మధ్యస్థ ప్రమాదం"
    if score >= 25:
        return "High Risk" if lang == "en" else "అధిక ప్రమాదం"
    return "Critical" if lang == "en" else "క్లిష్టమైన"


def _best_time_to_act(weather: WeatherData, lang: str) -> str:
    temp = weather.temperature_c
    humidity = weather.humidity_pct
    rain = weather.rain_1h_mm
    wind = weather.wind_speed_ms

    if rain > 2 or "rain" in weather.description.lower():
        msg_en = "Wait until 24–48 hours after rain stops. Spray early morning (6–9 AM) when leaves are dry."
        msg_te = "వర్షం ఆగిన 24–48 గంటల తర్వాత వేయండి. ఆకులు ఎండిన early morning (6–9 AM) spray."
    elif temp > 34:
        msg_en = "Avoid midday. Best window: 6:00–9:00 AM or after 5:00 PM when temperature drops below 30°C."
        msg_te = "మధ్యాహ్న avoid. best window: 6:00–9:00 AM లేదా 5:00 PM తర్వాత temp 30°C కంటే తక్కువ."
    elif humidity > 80:
        msg_en = "High humidity now — spray early morning with good drying period before noon."
        msg_te = "ఇప్పుడు తేమ అధికం — early morning spray, మధ్యాహ్నకు ముందు drying period."
    elif wind > 6:
        msg_en = "Wind is elevated — wait for calmer conditions (< 5 m/s) to prevent spray drift."
        msg_te = "గాలి elevated — spray drift preventకు calm conditions (< 5 m/s) వేచి."
    else:
        msg_en = "Conditions are favourable. Apply treatment tomorrow early morning (6:00–8:00 AM)."
        msg_te = "పరిస్థితులు favourable. రేపు early morning (6:00–8:00 AM) treatment apply."

    return msg_en if lang == "en" else msg_te


def _get_guidance(disease: str, lang: str) -> dict[str, list[str]]:
    entry = TREATMENT_GUIDANCE.get(disease) or TREATMENT_GUIDANCE.get(_DEFAULT_KEY, {})
    lang_data = entry.get(lang) or entry.get("en", {})
    return {
        "immediate_actions": lang_data.get("immediate_actions", []),
        "treatment": lang_data.get("treatment", []),
        "avoid": lang_data.get("avoid", []),
    }


def generate_advisory(
    detection: DetectionResult,
    weather: WeatherData,
    crop_type: str,
    health_score: float,
    language: str = "en",
) -> Advisory:
    """Combine disease detection and weather into a bilingual actionable advisory."""
    lang = "te" if language == "te" else "en"
    guidance = _get_guidance(detection.disease, lang)

    if lang == "te":
        if detection.is_healthy:
            whats_wrong = f"మీ {crop_type} పంట ఆరోగ్యంగా కనిపిస్తోంది. గుర్తించinable disease లక్షణాలు కనిపించలేదు."
        else:
            whats_wrong = (
                f"మీ {crop_type} ఆకులలో {detection.disease} లక్షణాలు కనిపిస్తున్నాయి. "
                f"లక్షణాలు: {detection.symptoms}"
            )
        summary = (
            f"{detection.disease} ({detection.confidence:.0%} confidence). "
            f"Health score: {health_score}/100. Weather risk: {weather.risk_level}."
        )
    else:
        if detection.is_healthy:
            whats_wrong = (
                f"Your {crop_type} crop appears healthy. No significant disease symptoms detected."
            )
        else:
            whats_wrong = (
                f"Detected signs consistent with **{detection.disease}** on your {crop_type} crop. "
                f"Symptoms: {detection.symptoms}"
            )
        summary = (
            f"{detection.disease} detected at {detection.confidence:.0%} confidence. "
            f"Health score: {health_score}/100. Weather risk: {weather.risk_level}."
        )

    warnings: list[str] = []
    if detection.image_quality == "poor":
        warnings.append(
            "Image quality is low — retake photo in good daylight for better accuracy."
            if lang == "en"
            else "చిత్ర నాణ్యత తక్కువ — మెరుగైన accuracyకు bright daylightలో మళ్లీ photo తీయండి."
        )
    if detection.detector_mode in ("mock", "opencv_heuristic"):
        warnings.append(
            "Using demo/heuristic detector — confirm diagnosis with local agriculture officer."
            if lang == "en"
            else "demo/heuristic detector ఉపయోగిస్తున్నారు — local agriculture officerతో diagnosis confirm చేయండి."
        )
    if weather.is_demo:
        warnings.append(
            "Weather data is in DEMO mode — connect OpenWeather API for live conditions."
            if lang == "en"
            else "Weather data DEMO modeలో — live conditionsకు OpenWeather API connect చేయండి."
        )
    if detection.confidence < CONFIDENCE_THRESHOLD:
        warnings.append(
            "Confidence is below threshold — consider expert validation before treatment."
            if lang == "en"
            else "confidence threshold కంటే తక్కువ — treatment ముందు expert validation consider."
        )

    return Advisory(
        whats_wrong=whats_wrong,
        disease=detection.disease,
        confidence=detection.confidence,
        confidence_label=_confidence_label(detection.confidence, lang),
        immediate_actions=guidance["immediate_actions"],
        treatment=guidance["treatment"],
        avoid=guidance["avoid"],
        weather_risks=weather.agricultural_risks,
        weather_risk_level=weather.risk_level,
        best_time_to_act=_best_time_to_act(weather, lang),
        health_score=health_score,
        health_label=_health_label(health_score, lang),
        summary=summary,
        warnings=warnings,
        language=lang,
    )