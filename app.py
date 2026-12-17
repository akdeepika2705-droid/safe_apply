import os
import re
import joblib
from flask import Flask, request, jsonify
from flask_cors import CORS

app = Flask(__name__)
CORS(app)

model = joblib.load("model.joblib")  # load once when server starts

NEGATION_PREFIX = r"\b(?:no|never|not|do\s+not|don't|without|zero)(?:\s+(?:ask|request|charge|collect|demand))?\b"


def is_negated(text, start_index):
    """Return True if a negation phrase appears within the preceding 60 chars."""
    window_start = max(0, start_index - 60)
    preceding = text[window_start:start_index]
    return bool(re.search(NEGATION_PREFIX, preceding, re.IGNORECASE))


SERIOUS_REASONS = {
    "Requests payment from applicants.",
    "Asks for sensitive banking or personal credentials.",
}

# (pattern, readable label, reason category, allow_negation_guard)
SUSPICIOUS_PATTERNS = [
    (
        r"(?:registration\s+fee|processing\s+fee|security\s+deposit|pay\s+to\s+apply|upfront\s+fee)",
        "Registration / upfront fee required",
        "Requests payment from applicants.",
        True,
    ),
    (
        r"(?:pay\s+for\s+training|training\s+fee)",
        "Pay for training",
        "Requests payment from applicants.",
        True,
    ),
    (
        r"(?:guaranteed\s+(?:placement|job|selection)|100%\s+placement)",
        "Guaranteed placement",
        "Makes unrealistic or guaranteed job promises.",
        True,
    ),
    (
        r"(?:no\s+interview|immediate\s+selection|direct\s+joining|spot\s+offer)",
        "No interview / immediate selection",
        "Skips standard hiring and verification steps.",
        False,
    ),
    (
        r"(?:\botp\b|share\s+(?:your\s+)?bank\s+details|provide\s+(?:your\s+)?bank\s+(?:account|details)|cvv|upi\s+pin|enter\s+(?:your\s+)?card\s+details)",
        "Share OTP or bank details",
        "Asks for sensitive banking or personal credentials.",
        True,
    ),
    (
        r"(?:whatsapp\s+only|telegram\s+only|dm\s+for\s+details)",
        "Informal contact channel only (WhatsApp/Telegram)",
        "Lacks verifiable corporate communication channels.",
        False,
    ),
    (
        r"(?:earn\s+₹?\s?\d{5,}\s*(?:per\s+day|daily|/day)|easy\s+money|part[- ]time\s+earn\s+huge)",
        "Unrealistic daily/easy income claim",
        "Contains unrealistic salary or earning promises.",
        False,
    ),
]


def extract_details(text):
    """Extract basic structured info using targeted regex patterns."""
    def find(patterns, flags=re.IGNORECASE):
        for p in patterns:
            m = re.search(p, text, flags)
            if m:
                return m.group(1).strip(" .,-:")
        return "Not specified"

    company = find(
        [
            r"(?i:company|organization|firm|about)\s*[:\-]\s*([^\n,;]{2,50})",
            r"(?:\bat\b|\bjoin\b)\s+([A-Z][A-Za-z0-9&.-]*(?:\s+[A-Z][A-Za-z0-9&.-]*){0,4}\s+(?:Ltd|Pvt|Inc|LLC|Technologies|Solutions|Corp|Limited))",
            r"(?:\bat\b|\bjoin\b)\s+([A-Z][A-Za-z0-9&.-]{2,30})",
        ],
        flags=0,
    )

    role = find([
        r"(?:role|position|job title|title|hiring for)\s*[:\-]\s*([^\n,;]{2,50})",
        r"we are hiring (?:a|an)?\s*([^\n,.]{3,45})",
    ])

    salary = find([
        r"(?:salary|ctc|package|stipend|pay)\s*[:\-]\s*([^\n]{2,40})",
        r"((?:₹|\brs\.?|\binr\b|\$)\s?\d[\d,]*(?:\.\d+)?\s*(?:k|lpa|lac|lakhs?|per\s+(?:month|year|day)|/month|/year)?)",
    ])

    location = find([
        r"(?:location|place|city|work location)\s*[:\-]\s*([^\n,;]{2,40})",
        r"\b(remote|work from home|wfh|hybrid)\b",
    ])

    experience = find([
        r"(?:experience|exp)\s*[:\-]\s*([^\n,;]{2,35})",
        r"(\d+\s*(?:\+|to|-)\s*\d*\s*years?\s*(?:of\s+experience)?|\bfreshers?\b)",
    ])

    return {
        "company": company,
        "role": role,
        "salary": salary,
        "location": location,
        "experience": experience,
    }


def analyze_red_flags(text, extracted):
    flagged_phrases = []
    reasons = set()

    for pattern, label, reason, guard_negation in SUSPICIOUS_PATTERNS:
        for match in re.finditer(pattern, text, re.IGNORECASE):
            if guard_negation and is_negated(text, match.start()):
                continue
            if label not in flagged_phrases:
                flagged_phrases.append(label)
            reasons.add(reason)
            break

    if extracted["company"] == "Not specified":
        reasons.add("No verifiable company details found in the posting.")
    if len(text.split()) < 10:
        reasons.add("Very short or vague job description and responsibilities.")

    return flagged_phrases, list(reasons)


@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json(silent=True) or {}
    text = str(data.get("text", "")).strip()
    if not text:
        return jsonify({"error": "Please paste a job description."}), 400

    score = float(model.predict_proba([text])[0][1])  # column 1 = fake
    extracted = extract_details(text)
    flagged_phrases, reasons = analyze_red_flags(text, extracted)

    has_serious_flag = bool(SERIOUS_REASONS & set(reasons))
    is_suspicious = score >= 0.5 or has_serious_flag or len(flagged_phrases) >= 2
    label = "SUSPICIOUS" if is_suspicious else "LIKELY GENUINE"

    if not reasons:
        reasons = (
            ["Language patterns resemble genuine job postings with no major red-flag phrases detected."]
            if not is_suspicious
            else ["Text patterns closely match known fraudulent postings in the training dataset."]
        )

    return jsonify({
        "label": label,
        "suspicion_score": round(score * 100, 1),
        "extracted": extracted,
        "flagged_phrases": flagged_phrases,
        "reasons": reasons,
    })


if __name__ == "__main__":
    # Set FLASK_DEBUG=1 locally only during development; keep off in production
    debug_mode = os.getenv("FLASK_DEBUG", "0") == "1"
    app.run(port=5000, debug=debug_mode)