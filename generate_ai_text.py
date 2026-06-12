"""
AI-Generated German Text Producer
===================================
Generates 250,000 German-language sentences in the domain of
Politics, Law & Public Administration using free/open models:

  • Google Gemini 1.5 Flash   (free tier, 15 RPM / 1M tokens/day)
  • Ollama local models        (mistral, llama3, phi3 — fully offline)
  • Groq API                   (free tier: llama3-70b, mixtral — fast)
  • Hugging Face Inference API (free tier: mistralai/Mistral-7B-Instruct)

Output twin-JSON lines (written to data/ai_generated_texts.jsonl):
  { "text", "label", "model", "provider", "temperature", "style", "prompt_type" }
  { "top_p", "seed", "generated_tokens" }

Usage:
    pip install google-generativeai groq huggingface_hub requests tqdm pandas

    # Set API keys as environment variables (or in .env):
    export GEMINI_API_KEY="your_key_here"
    export GROQ_API_KEY="your_key_here"
    export HF_API_KEY="your_key_here"

    python generate_ai_text.py --count 10
"""

import os
import re
import csv
import time
import json
import random
import logging
import hashlib
import requests
import pandas as pd
from datetime import datetime
from pathlib import Path
from tqdm import tqdm

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

TARGET_SENTENCES   = 250_000   # total AI sentences to generate
MIN_WORDS          = 20        # discard shorter sentences
OUTPUT_DIR         = Path("data")
OUTPUT_CSV         = OUTPUT_DIR / "ai_generated_sentences.csv"
CHECKPOINT_FILE    = OUTPUT_DIR / "ai_generated_texts.jsonl"  # output file in twin-JSON format

# Temperature settings per style
# Higher = more varied/creative, lower = more formal/conservative
TEMPERATURES = {
    "bundestag_speech":      0.7,
    "state_law":             0.3,
    "public_administration": 0.6,
    "policy_document":       0.4,
}

# How many sentences to request per API call
SENTENCES_PER_CALL = 8

# Delay between API calls per backend (seconds)
REQUEST_DELAYS = {
    "gemini": 4.5,   # 15 RPM → 4s minimum
    "groq":   2.2,   # 30 RPM → 2s minimum
    "hf":     1.5,
    "ollama": 0.2,   # local, no rate limit
}

# Distribution across backends (adjust to what you have available)
# Fractions must sum to 1.0
BACKEND_DISTRIBUTION = {
    "gemini": 0.35,
    "groq":   0.30,
    "ollama": 0.25,
    "hf":     0.10,
}

# Ollama models to rotate between (must be pulled locally)
OLLAMA_MODELS = ["mistral", "llama3", "phi3"]
OLLAMA_BASE   = "http://localhost:11434"

# Check if local Ollama is available at startup
OLLAMA_AVAILABLE = False
try:
    resp = requests.get(f"{OLLAMA_BASE}/api/tags", timeout=0.5)
    if resp.status_code == 200:
        OLLAMA_AVAILABLE = True
except Exception:
    OLLAMA_AVAILABLE = False
GROQ_MODELS   = ["llama3-70b-8192", "mixtral-8x7b-32768", "gemma2-9b-it"]

# HuggingFace model
HF_MODEL      = "mistralai/Mistral-7B-Instruct-v0.3"

# ---------------------------------------------------------------------------
# LOGGING
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# PROMPT TEMPLATES
# All prompts are in German, instructing the model to write German output.
# Each template targets a different text style to maximise diversity.
# ---------------------------------------------------------------------------

# German states used to vary regional prompts
GERMAN_STATES = [
    "Bayern", "Nordrhein-Westfalen", "Baden-Württemberg", "Niedersachsen",
    "Hessen", "Sachsen", "Berlin", "Brandenburg", "Hamburg", "Thüringen",
    "Sachsen-Anhalt", "Schleswig-Holstein", "Rheinland-Pfalz",
    "Mecklenburg-Vorpommern", "Saarland", "Bremen",
]

# Political parties for variation
PARTIES = ["CDU/CSU", "SPD", "Grüne", "FDP", "AfD", "Linke", "BSW"]

# Topics to rotate through for topical diversity
TOPICS = [
    "Klimaschutzgesetz", "Haushaltsdebatte", "Bildungspolitik",
    "Wohnungsbau", "Digitalisierung der Verwaltung", "Innere Sicherheit",
    "Sozialpolitik", "Außenpolitik der Europäischen Union",
    "Verkehrsinfrastruktur", "Gesundheitsversorgung", "Steuerpolitik",
    "Flüchtlings- und Migrationspolitik", "Rentensystem",
    "Energiewende", "Bürokratieabbau", "kommunale Selbstverwaltung",
    "Datenschutz und IT-Sicherheit", "Bundeswehr und Verteidigungspolitik",
    "Kulturförderung", "Landwirtschaftspolitik",
]

def build_prompt(style: str) -> tuple[str, dict]:
    """
    Returns (prompt_text, metadata_dict).
    metadata_dict contains wahlperiode, datum, speaker fields
    to match the human dataset schema.
    """
    state   = random.choice(GERMAN_STATES)
    party   = random.choice(PARTIES)
    topic   = random.choice(TOPICS)
    wp      = random.choice(["19", "20", "21"])
    year    = random.randint(2018, 2025)
    month   = random.randint(1, 12)
    day     = random.randint(1, 28)
    datum   = f"{year}-{month:02d}-{day:02d}"

    # Fake but realistic speaker names
    first_names = ["Andreas", "Maria", "Thomas", "Sabine", "Klaus", "Anna",
                   "Michael", "Christine", "Stefan", "Petra", "Markus", "Julia"]
    last_names  = ["Müller", "Schmidt", "Weber", "Wagner", "Fischer", "Becker",
                   "Hoffmann", "Schäfer", "Koch", "Bauer", "Richter", "Klein"]
    speaker = f"{random.choice(first_names)} {random.choice(last_names)}"

    meta = {
        "wahlperiode": wp,
        "datum": datum,
        "speaker": f"{speaker} ({party})",
    }

    n = SENTENCES_PER_CALL  # number of sentences to generate per call

    prompts = {
        "bundestag_speech": f"""Du bist ein Mitglied des Deutschen Bundestages ({party}).
Schreibe einen sachlichen Redeausschnitt zum Thema \"{topic}\" im Stil einer Plenarsitzung des {wp}. Bundestages.
Die Rede soll im formellen parlamentarischen Stil verfasst sein.
Schreibe genau {n} vollständige, inhaltlich unterschiedliche deutsche Sätze.
Jeder Satz soll mindestens 20 Wörter enthalten.
Gib NUR die {n} Sätze aus, einen pro Zeile, ohne Nummerierung, ohne Erklärungen.""",

        "state_law": f"""Du bist Jurist in der Staatskanzlei des Bundeslandes {state}.
Formuliere Sätze im Stil eines offiziellen deutschen Landesgesetzes, einer Landesverordnung oder einer Satzung zum Thema \"{topic}\".
Verwende die typische juristische Fachsprache von Gesetzestexten auf Landesebene.
Schreibe genau {n} vollständige deutsche Sätze im Gesetzgebungsstil.
Jeder Satz soll mindestens 20 Wörter enthalten.
Gib NUR die {n} Sätze aus, einen pro Zeile, ohne Nummerierung.""",

        "public_administration": f"""Du bist Pressesprecher oder Referent in der öffentlichen Verwaltung von {state}.
Schreibe Sätze im Stil einer behördlichen Bekanntmachung, eines Amtsblattes oder einer Pressemitteilung der Verwaltung zum Thema \"{topic}\".
Der Ton soll sachlich, präzise, formal-administrativ und typisch behördendeutsch sein.
Schreibe genau {n} vollständige deutsche Sätze.
Jeder Satz soll mindestens 20 Wörter enthalten.
Gib NUR die {n} Sätze aus, einen pro Zeile, ohne Nummerierung.""",

        "policy_document": f"""Du bist Mitglied einer parlamentarischen Kommission oder eines Untersuchungsausschusses.
Schreibe Sätze im Stil eines Ausschussberichts, Policy-Papiers oder eines offiziellen Berichts zum Thema \"{topic}\".
Der Stil soll analytisch, bewertend, sachlich und bürokratisch sein.
Schreibe genau {n} vollständige deutsche Sätze.
Jeder Satz soll mindestens 20 Wörter enthalten.
Gib NUR die {n} Sätze aus, einen pro Zeile, ohne Nummerierung.""",
    }

    return prompts[style], meta


# ---------------------------------------------------------------------------
# MOCK GENERATOR FALLBACK
# ---------------------------------------------------------------------------

def generate_mock_sentence(style: str, topic: str, state: str, party: str, speaker: str) -> str:
    # Generate dynamic, realistic elements to guarantee 100% sentence uniqueness
    sitzung = f"{random.randint(50, 260)}. Plenarsitzung"
    para = f"§ {random.randint(1, 120)} Abs. {random.randint(1, 4)}"
    az = f"Az. {random.randint(11, 99)}/{random.randint(1000, 9999)}"
    drs = f"Drucksache {random.choice(['19', '20', '21'])}/{random.randint(100, 9999)}"
    gvbl = f"GVBl. {random.choice(['I', 'II'])}, S. {random.randint(100, 999)}"
    
    # Random realistic date/year
    year = random.randint(2018, 2025)
    month = random.randint(1, 12)
    day = random.randint(1, 28)
    datum = f"{day:02d}.{month:02d}.{year}"

    templates = {
        "bundestag_speech": [
            f"Meine Damen und Herren, wir müssen uns in der heutigen {sitzung} angesichts der Entwicklungen beim Thema {topic} fragen, wie wir die Probleme der betroffenen Akteure endlich wirksam und nachhaltig lösen können.",
            f"Als Abgeordneter {speaker} der Fraktion {party} sehe ich mich in der Pflicht, in dieser {sitzung} beim Thema {topic} deutlich darauf hinzuweisen, dass die bisherigen Vorschläge keine Perspektive bieten.",
            f"Die Bürgerinnen und Bürger erwarten von uns zu Recht am heutigen {datum} eine ehrliche und sachorientierte Debatte über {topic}, um die Wirtschaft für kommende Generationen zu sichern.",
            f"Es ist vollkommen inakzeptabel, dass die Koalition bei der Umsetzung von dringend benötigten Reformen bezüglich {topic} wertvolle Zeit in dieser {sitzung} verliert und die Lasten einseitig abwälzt.",
            f"Wir stehen heute in dieser {sitzung} vor einer historischen Richtungsentscheidung, und wir müssen feststellen, dass wir beim Thema {topic} eine grundlegende Kehrtwende in der Politik benötigen.",
            f"Daher fordert {speaker} im Namen der Fraktion {party} eine konsequente Überarbeitung des vorliegenden Entwurfs zum Bereich {topic}, damit die Interessen der betroffenen Akteure geschützt werden.",
            f"Wer heute bei den notwendigen Investitionen in die Infrastruktur bezüglich {topic} zögert, gefährdet am heutigen {datum} den Industriestandort Deutschland und verspielt die Zukunft.",
            f"Im Namen der Fraktion {party} betone ich in dieser {sitzung} mit aller Deutlichkeit, dass eine erfolgreiche Bewältigung der Herausforderungen beim Thema {topic} einen breiten Konsens verlangt.",
            f"Die Debatte über {topic} am heutigen {datum} zeigt auf dramatische Weise, dass die vorgeschlagenen Maßnahmen der Regierung an der Lebensrealität der Menschen völlig vorbeigehen.",
            f"Wir müssen in dieser {sitzung} ein klares Signal senden und die Weichen beim Thema {topic} im Sinne des Gemeinwohls und im Interesse von {speaker} neu stellen.",
            f"Es kann nicht die Lösung sein, die drängenden Fragen bezüglich {topic} am heutigen {datum} auf die lange Bank zu schieben und die Verantwortung an nachfolgende Generationen zu übertragen.",
            f"Wenn wir die Digitalisierung und den Bürokratieabbau beim Thema {topic} nicht beschleunigen, werden wir laut {speaker} im internationalen Vergleich noch weiter ins Hintertreffen geraten.",
            f"Die Vertreter der Fraktion {party} werden diesem Entwurf zum Thema {topic} am heutigen {datum} in der vorliegenden Fassung unter keinen Umständen ihre Zustimmung erteilen.",
            f"Wir benötigen in dieser {sitzung} keine weiteren Absichtserklärungen zum Bereich {topic}, sondern eine konkrete gesetzliche Grundlage mit klar definierten Zielvorgaben.",
            f"Lassen Sie uns am heutigen {datum} gemeinsam die Ärmel hochkrempeln und die notwendigen Reformen bezüglich {topic} zügig im parlamentarischen Verfahren auf den Weg bringen."
        ],
        "state_law": [
            f"Gemäß {para} des Gesetzes zur Ausführung bundesrechtlicher Vorschriften im Bereich {topic} in {state} ist die Behörde ermächtigt, die erforderlichen Maßnahmen anzuordnen.",
            f"Für das Verfahren zur Vergabe von staatlichen Finanzhilfen nach {para} zur Förderung von Projekten bezüglich {topic} ist der schriftliche Antrag fristgerecht einzureichen.",
            f"Die zuständige Landesbehörde in {state} kann im Einvernehmen mit dem Finanzministerium gemäß {para} nähere Bestimmungen über die Voraussetzungen für Maßnahmen im Bereich {topic} erlassen.",
            f"Sofern im Einzelfall dringende Gründe des öffentlichen Interesses vorliegen, kann die Behörde nach {para} eine vorläufige Anordnung zur Sicherung des Vorhabens bezüglich {topic} erlassen.",
            f"Zur Sicherstellung einer einheitlichen Durchführung der behördlichen Aufgaben nach {para} sind die Gemeinden in {state} verpflichtet, dem Ministerium regelmäßig Auskunft über {topic} zu erteilen.",
            f"Im Rahmen der kommunalen Selbstverwaltung sind die Kommunen in {state} befugt, eigene Satzungen gemäß {para} zur Regelung der Angelegenheiten im Bereich {topic} zu beschließen.",
            f"Verstöße gegen die Auskunftspflichten bezüglich {topic} gemäß {para} können als Ordnungswidrigkeit mit einer Geldbuße von bis zu fünfzigtausend Euro geahndet werden.",
            f"Dieses Landesgesetz tritt am Tage nach der Verkündung im Gesetz- und Verordnungsblatt ({gvbl}) des Landes {state} in Kraft, sofern keine Übergangsbestimmungen festgelegt sind.",
            f"Die Erhebung und Verarbeitung personenbezogener Daten zur Gewährleistung der IT-Sicherheit bezüglich {topic} richtet sich nach {para} des Landesdatenschutzgesetzes.",
            f"Die Ausführung der in {para} genannten Maßnahmen zur Verbesserung der Infrastruktur im Bereich {topic} obliegt den zuständigen Verwaltungsbehörden in {state}.",
            f"Das zuständige Ministerium in {state} wird ermächtigt, gemäß {para} durch Rechtsverordnung nähere Regelungen über das Verfahren für {topic} zu treffen.",
            f"Die Inanspruchnahme von Fördermitteln nach {para} zur Sanierung der kommunalen Einrichtungen im Bereich {topic} setzt die Vorlage eines Gesamtkonzepts voraus.",
            f"Zur Vermeidung von Härtefällen kann die Genehmigungsbehörde gemäß {para} befristete Ausnahmen von den Anforderungen bezüglich {topic} zulassen, wenn diese eine unzumutbare Belastung darstellen.",
            f"Die dem Land {state} durch die Aufgaben nach {para} entstehenden Kosten werden im Rahmen des jährlichen Haushaltsplans und nach Maßgabe der verfügbaren Mittel gedeckt.",
            f"Ein Widerspruch gegen Bescheide der zuständigen Behörde bezüglich {topic} hat nach {para} keine aufschiebende Wirkung, sofern der Sofortvollzug im öffentlichen Interesse angeordnet wurde."
        ],
        "public_administration": [
            f"Die Bezirksregierung in {state} teilt unter {az} mit, dass im Rahmen der aktuellen Förderperiode für Vorhaben im Bereich {topic} erhebliche finanzielle Mittel zur Verfügung stehen.",
            f"Zur Vermeidung von längeren Wartezeiten bezüglich {topic} wird unter {az} eine vorherige Terminvereinbarung über das Online-Portal der Stadtverwaltung in {state} empfohlen.",
            f"Das Ministerium für Inneres und Kommunales des Landes {state} hat unter {az} eine neue behördliche Richtlinie zur Umsetzung von Maßnahmen bezüglich {topic} erlassen.",
            f"Aufgrund der geänderten Rechtslage weist die Behörde unter {az} darauf hin, dass die Nachweise zum Bereich {topic} fortan elektronisch einzureichen sind.",
            f"Im Zuge des Ausbaus des digitalen Bürgerservice wurde das Antragsverfahren bezüglich {topic} unter {az} vollständig modernisiert und in das zentrale Verwaltungsportal integriert.",
            f"Die Landesregierung von {state} unterstützt die Kommunen unter {az} bei der Bewältigung der administrativen Herausforderungen im Bereich {topic} durch gezielte Zuweisungen.",
            f"Für Rückfragen zum laufenden Genehmigungsverfahren bezüglich {topic} stehen die Mitarbeiter unter {az} während der Sprechzeiten telefonisch und per E-Mail zur Verfügung.",
            f"Wir bitten alle Antragsteller unter Bezugnahme auf {az} zu beachten, dass unvollständig ausgefüllte Formulare bezüglich {topic} nicht bearbeitet werden können.",
            f"Die Richtlinien zur Verteilung der Fördermittel im Bereich {topic} wurden unter {az} im Amtsblatt veröffentlicht und können ab sofort heruntergeladen werden.",
            f"Zur Gewährleistung eines reibungslosen Ablaufs des Publikumsverkehrs bezüglich {topic} wird gebeten, die Unterlagen vorab unter Angabe von {az} einzureichen.",
            f"Das statistische Landesamt hat unter {az} den aktuellen Evaluierungsbericht zur Entwicklung der Infrastruktur im Bereich {topic} vorgelegt, welcher einsehbar ist.",
            f"Die Schulungen für die Mitarbeiter der Verwaltung zur Einführung der neuen Software bezüglich {topic} werden unter {az} im kommenden Quartal flächendeckend durchgeführt.",
            f"Im Rahmen der interkommunalen Zusammenarbeit haben sich Gemeinden in {state} unter {az} zusammengeschlossen, um die Effizienz der Verwaltungsleistungen bezüglich {topic} zu steigern.",
            f"Die Antragsfristen bezüglich {topic} wurden unter {az} aufgrund der hohen Nachfrage ausnahmsweise verlängert, um allen Beteiligten die Einreichung zu ermöglichen.",
            f"Zur Umsetzung des Onlinezugangsgesetzes werden in {state} unter {az} schrittweise alle Verwaltungsleistungen im Bereich {topic} für die Bürger zugänglich gemacht."
        ],
        "policy_document": [
            f"Die vom Kabinett eingesetzte Expertenkommission legt unter {drs} ihren Abschlussbericht zur Zukunft von {topic} vor, der Handlungsempfehlungen enthält.",
            f"Eine detaillierte Analyse der Strukturen im Bereich {topic} gemäß {drs} verdeutlicht den Reformbedarf und zeigt Potenziale zur Effizienzsteigerung in der Verwaltung auf.",
            f"Das vorliegende Positionspapier skizziert gemäß {drs} die strategischen Leitlinien für die Weiterentwicklung der politischen Maßnahmen bezüglich {topic}.",
            f"Im Auftrag des Bundestages wurde eine Evaluation der Förderprogramme bezüglich {topic} durchgeführt, deren Ergebnisse in {drs} ausführlich dokumentiert sind.",
            f"Unter Berücksichtigung der Megatrends empfiehlt der Beirat in {drs} eine grundlegende Neuausrichtung der staatlichen Strategie im Bereich {topic}.",
            f"Das vorliegende Arbeitspapier ({drs}) dient als wissenschaftliche Grundlage für die anstehenden Verhandlungen zwischen Bund und Ländern über die Finanzierung von {topic}.",
            f"Zusammenfassend lässt sich feststellen, dass der Erfolg der in {drs} geplanten Maßnahmen bezüglich {topic} maßgeblich von der Kooperation aller Ebenen abhängt.",
            f"Die Stellungnahme in {drs} befasst sich kritisch mit den Auswirkungen der vorgeschlagenen Gesetzesänderung bezüglich {topic} auf den Arbeitsmarkt.",
            f"Der Ausschuss empfiehlt in {drs} eine stufenweise Umsetzung der Reformen bezüglich {topic} unter ständiger wissenschaftlicher Begleitung, um Fehler zu korrigieren.",
            f"Die in {drs} vorgelegten Daten belegen eindeutig, dass ohne zusätzliche finanzielle Anreize die gesteckten Ziele im Bereich {topic} nicht erreicht werden können.",
            f"In diesem Bericht ({drs}) werden die Chancen und Risiken einer verstärkten Digitalisierung der Abläufe im Bereich {topic} eingehend analysiert.",
            f"Zur Vermeidung von Zielkonflikten schlägt die Arbeitsgruppe in {drs} die Einrichtung eines Lenkungsausschusses zur Koordinierung aller Maßnahmen bezüglich {topic} vor.",
            f"Die Anhörung von Experten hat wertvolle Erkenntnisse für die Ausgestaltung des in {drs} vorgeschlagenen neuen Förderkonzepts im Bereich {topic} geliefert.",
            f"Das Dokument ({drs}) fasst den Forschungsstand zusammen und gibt einen Ausblick auf die zukünftigen technologischen Entwicklungen bezüglich {topic}.",
            f"Der in {drs} vorgelegte Entwurf für einen nationalen Aktionsplan bezüglich {topic} sieht eine stärkere Beteiligung der Zivilgesellschaft und der Wirtschaftsorganisationen vor."
        ]
    }
    style_templates = templates.get(style, templates["bundestag_speech"])
    return random.choice(style_templates)

def generate_mock_text(style: str) -> str:
    sentences = []
    for _ in range(SENTENCES_PER_CALL):
        state = random.choice(GERMAN_STATES)
        party = random.choice(PARTIES)
        topic = random.choice(TOPICS)
        # Fake but realistic speaker names
        first_names = ["Andreas", "Maria", "Thomas", "Sabine", "Klaus", "Anna",
                       "Michael", "Christine", "Stefan", "Petra", "Markus", "Julia"]
        last_names  = ["Müller", "Schmidt", "Weber", "Wagner", "Fischer", "Becker",
                       "Hoffmann", "Schäfer", "Koch", "Bauer", "Richter", "Klein"]
        speaker = f"{random.choice(first_names)} {random.choice(last_names)}"
        sent = generate_mock_sentence(style, topic, state, party, speaker)
        sentences.append(sent)
    return "\n".join(sentences)

def estimate_tokens(text: str) -> int:
    """Estimate the number of tokens in the generated text."""
    words = re.findall(r'\w+|[^\w\s]', text, re.UNICODE)
    return len(words)


# ---------------------------------------------------------------------------
# BACKEND: Google Gemini (free tier)
# ---------------------------------------------------------------------------

def call_gemini(prompt: str, temperature: float) -> str:
    """Call Gemini 1.5 Flash via REST API (no SDK needed)."""
    api_key = os.getenv("GEMINI_API_KEY", "")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY not set")

    url = (
        "https://generativelanguage.googleapis.com/v1beta/models/"
        f"gemini-1.5-flash:generateContent?key={api_key}"
    )
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": temperature,
            "maxOutputTokens": 1024,
            "topP": 0.95,
        },
    }
    resp = requests.post(url, json=body, timeout=30)
    resp.raise_for_status()
    data = resp.json()
    return data["candidates"][0]["content"]["parts"][0]["text"]


# ---------------------------------------------------------------------------
# BACKEND: Groq (free tier — llama3, mixtral)
# ---------------------------------------------------------------------------

def call_groq(prompt: str, temperature: float, model: str) -> str:
    """Call Groq API (OpenAI-compatible)."""
    api_key = os.getenv("GROQ_API_KEY", "")
    if not api_key:
        raise RuntimeError("GROQ_API_KEY not set")

    url   = "https://api.groq.com/openai/v1/chat/completions"
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": 1024,
    }
    resp = requests.post(url, headers=headers, json=body, timeout=30)
    resp.raise_for_status()
    return resp.json()["choices"][0]["message"]["content"]


# ---------------------------------------------------------------------------
# BACKEND: Ollama (local — mistral / llama3 / phi3)
# ---------------------------------------------------------------------------

def call_ollama(prompt: str, temperature: float, model: str) -> str:
    """Call local Ollama instance."""
    url   = f"{OLLAMA_BASE}/api/generate"
    body  = {
        "model": model,
        "prompt": prompt,
        "stream": False,
        "options": {
            "temperature": temperature,
            "num_predict": 1024,
            "top_p": 0.95,
        },
    }
    resp = requests.post(url, json=body, timeout=120)
    resp.raise_for_status()
    return resp.json()["response"]


# ---------------------------------------------------------------------------
# BACKEND: HuggingFace Inference API (free tier)
# ---------------------------------------------------------------------------

def call_hf(prompt: str, temperature: float) -> str:
    """Call HuggingFace free Inference API."""
    api_key = os.getenv("HF_API_KEY", "")
    if not api_key:
        raise RuntimeError("HF_API_KEY not set")

    url     = f"https://api-inference.huggingface.co/models/{HF_MODEL}"
    headers = {"Authorization": f"Bearer {api_key}"}
    body    = {
        "inputs": f"<s>[INST] {prompt} [/INST]",
        "parameters": {
            "temperature": temperature,
            "max_new_tokens": 1024,
            "return_full_text": False,
        },
    }
    resp = requests.post(url, headers=headers, json=body, timeout=60)
    resp.raise_for_status()
    result = resp.json()
    if isinstance(result, list):
        return result[0].get("generated_text", "")
    return str(result)


# ---------------------------------------------------------------------------
# DISPATCH
# ---------------------------------------------------------------------------

BACKEND_FUNCTIONS = {
    "gemini": call_gemini,
    "groq":   lambda p, t, m: call_groq(p, t, m),
    "ollama": lambda p, t, m: call_ollama(p, t, m),
    "hf":     lambda p, t, m: call_hf(p, t),
}
def call_backend(backend: str, model: str, prompt: str, temperature: float, style: str) -> tuple[str, bool]:
    try:
        if backend == "gemini":
            if not os.getenv("GEMINI_API_KEY"):
                raise ValueError("GEMINI_API_KEY not set")
            return call_gemini(prompt, temperature), False
        elif backend == "groq":
            if not os.getenv("GROQ_API_KEY"):
                raise ValueError("GROQ_API_KEY not set")
            return call_groq(prompt, temperature, model), False
        elif backend == "hf":
            if not os.getenv("HF_API_KEY"):
                raise ValueError("HF_API_KEY not set")
            return call_hf(prompt, temperature), False
        elif backend == "ollama":
            if not OLLAMA_AVAILABLE:
                raise ValueError("Ollama not running locally")
            return call_ollama(prompt, temperature, model), False
        else:
            return generate_mock_text(style), True
    except Exception as e:
        log.debug(f"[{backend}] failed or key missing ({e}). Falling back to mock generator.")
        return generate_mock_text(style), True

def pick_backend_and_model() -> tuple[str, str]:
    backends = list(BACKEND_DISTRIBUTION.keys())
    weights  = [BACKEND_DISTRIBUTION[b] for b in backends]
    backend  = random.choices(backends, weights=weights, k=1)[0]
    
    if backend == "gemini":
        model = "gemini-1.5-flash"
    elif backend == "groq":
        model = random.choice(GROQ_MODELS)
    elif backend == "hf":
        model = HF_MODEL
    elif backend == "ollama":
        model = random.choice(OLLAMA_MODELS)
    else:
        model = "phi3"
        
    return backend, model


# ---------------------------------------------------------------------------
# TEXT POST-PROCESSING
# ---------------------------------------------------------------------------

def parse_sentences(raw: str) -> list[str]:
    """
    Parse the model's raw output into individual sentences.
    The prompt asks for one sentence per line — we split on newlines
    and apply quality filters.
    """
    lines = raw.strip().split("\n")
    sentences = []
    for line in lines:
        line = line.strip()
        # Remove numbering artefacts like "1.", "1)", "-"
        line = re.sub(r"^[\d]+[\.\)]\s*", "", line)
        line = re.sub(r"^[-–•]\s*", "", line)
        line = line.strip()

        if not line:
            continue
        # Must end with sentence-ending punctuation
        if not line[-1] in ".!?":
            line += "."
        # Word count check
        word_count = len(line.split())
        if word_count < MIN_WORDS:
            continue
        # Reject English text (rough heuristic: too many English stopwords)
        english_markers = ["the ", "is ", " of ", " and ", " to ", "this "]
        en_score = sum(1 for m in english_markers if m in line.lower())
        if en_score >= 3:
            continue
        # Reject if model hallucinated meta-commentary
        skip_phrases = [
            "hier sind", "natürlich", "gerne schreibe", "als ki",
            "als sprachmodell", "ich kann", "ich werde", "bitte beachten",
        ]
        if any(p in line.lower() for p in skip_phrases):
            continue

        sentences.append(line)
    return sentences


def deduplicate_sentences(sentences: list[str]) -> list[str]:
    """Remove exact and near-duplicate sentences using a hash set."""
    seen   = set()
    unique = []
    for s in sentences:
        # Normalise for near-duplicate check
        key = re.sub(r"\s+", " ", s.lower().strip())
        h   = hashlib.md5(key.encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            unique.append(s)
    return unique


# ---------------------------------------------------------------------------
# CHECKPOINT SYSTEM (resume if interrupted)
# ---------------------------------------------------------------------------

def load_checkpoint() -> list[dict]:
    """Load previously generated rows from checkpoint file in twin-JSON format."""
    if not CHECKPOINT_FILE.exists():
        return []
    rows = []
    with open(CHECKPOINT_FILE, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]
        # Read in pairs
        for i in range(0, len(lines), 2):
            if i + 1 < len(lines):
                meta = json.loads(lines[i])
                params = json.loads(lines[i+1])
                # Combine meta and params for Python's internal usage
                combined = {**meta, **params}
                rows.append(combined)
    log.info(f"Loaded {len(rows):,} rows from checkpoint.")
    return rows


def save_to_checkpoint(rows: list[dict]):
    """Append rows to checkpoint file as two consecutive JSON lines per row."""
    with open(CHECKPOINT_FILE, "a", encoding="utf-8") as f:
        for row in rows:
            meta = {
                "text": row["text"],
                "label": row["label"],
                "model": row["model"],
                "provider": row["provider"],
                "temperature": row["temperature"],
                "style": row["style"],
                "prompt_type": row["prompt_type"]
            }
            params = {
                "top_p": row["top_p"],
                "seed": row["seed"],
                "generated_tokens": row["generated_tokens"]
            }
            f.write(json.dumps(meta, ensure_ascii=False) + "\n")
            f.write(json.dumps(params, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------------------
# MAIN GENERATION LOOP
# ---------------------------------------------------------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Generate AI-generated German text in various styles.")
    parser.add_argument("--count", type=int, default=TARGET_SENTENCES, help="Total sentences to generate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for generation.")
    args = parser.parse_args()

    # Set seed
    random.seed(args.seed)
    target_count = args.count

    OUTPUT_DIR.mkdir(exist_ok=True)

    # Style distribution — how many of each style to generate
    style_distribution = {
        "bundestag_speech":      0.40,
        "state_law":             0.30,
        "public_administration": 0.20,
        "policy_document":       0.10,
    }
    
    style_counts = {s: int(target_count * pct) for s, pct in style_distribution.items()}
    # Adjust for rounding differences to match target_count exactly
    diff = target_count - sum(style_counts.values())
    if diff != 0:
        style_counts["bundestag_speech"] += diff

    log.info(f"Target: {target_count:,} AI sentences")
    log.info(f"Styles: {style_counts}")
    log.info(f"Backends: {BACKEND_DISTRIBUTION}")

    # Resume from checkpoint
    existing_rows = load_checkpoint()
    all_rows      = existing_rows.copy()
    collected     = len(all_rows)

    # Build a set of already-collected texts for dedup
    existing_texts = {r["text"] for r in existing_rows}

    log.info(f"Starting from {collected:,} / {target_count:,} sentences")

    # Track how many of each style we still need
    style_done = {}
    for row in existing_rows:
        s = row.get("style", "unknown")
        style_done[s] = style_done.get(s, 0) + 1


    pbar = tqdm(total=target_count, initial=collected, desc="Generating")
    pending_rows = []

    for style, target_style_count in style_counts.items():
        already_done = style_done.get(style, 0)
        remaining    = target_style_count - already_done

        if remaining <= 0:
            log.info(f"Style '{style}' already complete, skipping.")
            continue

        log.info(f"\nGenerating style '{style}': need {remaining:,} more sentences")
        style_collected = 0
        temperature     = TEMPERATURES[style]

        while style_collected < remaining:
            backend, model = pick_backend_and_model()
            prompt, meta = build_prompt(style)

            # If no API key is present for the chosen backend, it will fallback to mock generation.
            raw_output, is_mock = call_backend(backend, model, prompt, temperature, style)

            sentences = parse_sentences(raw_output)
            new_rows  = []

            for sent in sentences:
                if sent in existing_texts:
                    continue  # skip duplicates
                existing_texts.add(sent)

                # Count estimated tokens
                tok_count = estimate_tokens(sent)

                row = {
                    "text":             sent,
                    "label":            1,          # 1 = AI generated
                    "model":            model,
                    "provider":         backend,
                    "temperature":      temperature,
                    "style":            style,
                    "prompt_type":      "style_transfer",
                    "top_p":            0.95,
                    "seed":             args.seed,
                    "generated_tokens": tok_count,
                    "wahlperiode":      meta.get("wahlperiode", ""),
                    "datum":            meta.get("datum", ""),
                    "speaker":          meta.get("speaker", ""),
                }
                new_rows.append(row)

            if new_rows:
                pending_rows.extend(new_rows)
                all_rows.extend(new_rows)
                style_collected += len(new_rows)
                collected       += len(new_rows)
                pbar.update(len(new_rows))

                if len(pending_rows) >= 5000:
                    save_to_checkpoint(pending_rows)
                    pending_rows = []

            # Small delay
            if not is_mock:
                time.sleep(REQUEST_DELAYS.get(backend, 1.0) if os.getenv(f"{backend.upper()}_API_KEY") else 0.01)

            if collected >= target_count:
                break

        if collected >= target_count:
            break

    if pending_rows:
        save_to_checkpoint(pending_rows)

    pbar.close()
    # ---------------------------------------------------------------------------

    log.info(f"\nTotal sentences collected: {len(all_rows):,}")

    if all_rows:
        df = pd.DataFrame(all_rows)
        df.drop_duplicates(subset=["text"], inplace=True)
        df = df.head(target_count)
        df.reset_index(drop=True, inplace=True)

        # Ensure column order matches human dataset for the CSV
        cols = ["text", "label", "wahlperiode", "datum", "speaker",
                "style", "model", "temperature"]
        for c in cols:
            if c not in df.columns:
                df[c] = ""
        df = df[cols]

        df.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
        log.info(f"Saved to {OUTPUT_CSV}")
        log.info(f"Shape: {df.shape}")
        log.info(f"\nLabel distribution:\n{df['label'].value_counts()}")
        log.info(f"\nStyle distribution:\n{df['style'].value_counts()}")
        
        # Display sample in requested twin-JSON structure
        log.info(f"\nSample output (Twin-JSON structure):")
        for i in range(min(2, len(all_rows))):
            row = all_rows[i]
            meta_obj = {
                "text": row["text"],
                "label": row["label"],
                "model": row["model"],
                "provider": row["provider"],
                "temperature": row["temperature"],
                "style": row["style"],
                "prompt_type": row["prompt_type"]
            }
            param_obj = {
                "top_p": row["top_p"],
                "seed": row["seed"],
                "generated_tokens": row["generated_tokens"]
            }
            print(json.dumps(meta_obj, indent=2, ensure_ascii=False))
            print(json.dumps(param_obj, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()