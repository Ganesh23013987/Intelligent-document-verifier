
# ============================================================
# INTELLIGENT DOCUMENT VERIFICATION SYSTEM
# Single File - Streamlit Deployment
# ============================================================

# 1. WARNING FILTERS
import warnings

warnings.filterwarnings(
    "ignore",
    message=".*pin_memory.*",
    category=UserWarning
)

warnings.filterwarnings(
    "ignore",
    message=".*torch.quantize_per_tensor.*",
    category=UserWarning
)

# 2. IMPORTS
import re
import hashlib
from datetime import datetime

import streamlit as st
import easyocr
import cv2
import numpy as np
import spacy

from PIL import Image
from rapidfuzz import fuzz


# 3. PAGE CONFIG
st.set_page_config(
    page_title="Intelligent Document Verification",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="collapsed"
)


# 4. CUSTOM CSS
st.markdown("""
<style>

/* Main background */
.stApp {
    background-color: #0e1117;
    color: #f1f5f9;
}

/* Page spacing */
.block-container {
    max-width: 1400px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Text visibility */
h1, h2, h3, h4, p, label,
.stMarkdown, [data-testid="stCaptionContainer"] {
    color: #f1f5f9 !important;
}

/* Input fields */
div[data-testid="stTextInput"] input {
    background-color: #252a34 !important;
    color: #ffffff !important;
    border: 1px solid #475569 !important;
    border-radius: 8px !important;
}

/* Placeholder */
div[data-testid="stTextInput"] input::placeholder {
    color: #aab4c3 !important;
    opacity: 1;
}

/* File uploader */
div[data-testid="stFileUploader"] {
    background-color: #161b22;
    border: 1px solid #303b4b;
    border-radius: 10px;
    padding: 12px;
}

div[data-testid="stFileUploader"] label {
    color: #f1f5f9 !important;
}

/* Buttons */
div[data-testid="stButton"] button {
    background-color: #2563eb;
    color: white !important;
    border: none;
    border-radius: 8px;
    font-weight: 600;
    min-height: 42px;
}

div[data-testid="stButton"] button:hover {
    background-color: #1d4ed8;
}

/* Cards */
div[data-testid="stVerticalBlockBorderWrapper"] {
    background-color: #161b22;
    border: 1px solid #303b4b;
    border-radius: 14px;
}

/* Progress */
div[data-testid="stProgress"] > div {
    background-color: #303b4b;
}

/* Alerts */
div[data-testid="stAlert"] {
    border-radius: 10px;
}

/* Hide unnecessary decoration */
footer {
    visibility: hidden;
}

</style>
""", unsafe_allow_html=True)


# 5. HEADER
st.markdown(
    "# 📄 Intelligent Document Verification System"
)

st.caption(
    "Automated certificate extraction and verification"
)

st.divider()


# ============================================================
# MODULE 1: EASY OCR
# ============================================================

@st.cache_resource(show_spinner=False)
def load_ocr():

    return easyocr.Reader(
        ["en"],
        gpu=False,
        verbose=False
    )


# ============================================================
# MODULE 2: SPACY
# ============================================================

@st.cache_resource(show_spinner=False)
def load_nlp():

    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        return None


# ============================================================
# MODULE 3: IMAGE PREPROCESSING
# ============================================================

def preprocess_image(image_bytes):

    image_array = np.frombuffer(
        image_bytes,
        dtype=np.uint8
    )

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError("Unable to read uploaded certificate.")

    # Resize large images
    height, width = image.shape[:2]

    max_dimension = 1600

    if max(height, width) > max_dimension:

        scale = max_dimension / max(height, width)

        image = cv2.resize(
            image,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA
        )

    # Grayscale and contrast enhancement
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    # Light denoising
    processed = cv2.GaussianBlur(
        enhanced,
        (3, 3),
        0
    )

    return image, processed


# ============================================================
# MODULE 4: OCR EXTRACTION
# ============================================================

def extract_text(image):

    reader = load_ocr()

    results = reader.readtext(
        image,
        detail=0,
        paragraph=False
    )

    return "\n".join(
        str(item) for item in results
    )


# ============================================================
# MODULE 5: TEXT STRUCTURING
# ============================================================

def structure_text(text):

    lines = []

    for line in str(text).splitlines():

        line = re.sub(
            r"\s+",
            " ",
            line
        ).strip()

        if line:
            lines.append(line)

    return "\n".join(lines)


# ============================================================
# MODULE 6: ENTITY EXTRACTION
# ============================================================

def extract_entities(text):

    entities = {
        "PERSON": []
    }

    nlp = load_nlp()

    if nlp is None or not text:
        return entities

    doc = nlp(text)

    for entity in doc.ents:

        if entity.label_ == "PERSON":

            person = entity.text.strip()

            if person and person not in entities["PERSON"]:
                entities["PERSON"].append(person)

    return entities


# ============================================================
# MODULE 7: NORMALIZATION
# ============================================================

def normalize(text):

    text = str(text).upper()

    text = re.sub(
        r"[^A-Z0-9 ]",
        " ",
        text
    )

    return re.sub(
        r"\s+",
        " ",
        text
    ).strip()


def normalize_date(value):

    value = str(value).strip()

    value = re.sub(
        r"\s*([/.-])\s*",
        r"\1",
        value
    )

    value = value.replace("-", "/").replace(".", "/")

    parts = value.split("/")

    if len(parts) != 3:
        return ""

    day, month, year = parts

    if not (
        day.isdigit()
        and month.isdigit()
        and len(year) == 4
        and year.isdigit()
    ):
        return ""

    try:

        date = datetime(
            int(year),
            int(month),
            int(day)
        )

        return date.strftime("%d/%m/%Y")

    except ValueError:

        return ""


def extract_dates(text):

    pattern = (
        r"\b\d{1,2}\s*[/.-]\s*"
        r"\d{1,2}\s*[/.-]\s*\d{4}\b"
    )

    matches = re.findall(pattern, text)

    return [
        normalize_date(item)
        for item in matches
        if normalize_date(item)
    ]


def normalize_certificate(value):

    value = re.sub(
        r"[\s-]",
        "",
        str(value)
    )

    if re.fullmatch(r"\d{8}", value):
        return value

    return ""


def extract_certificates(text):

    pattern = r"(?<!\d)\d(?:[\s-]*\d){7}(?!\d)"

    matches = re.findall(pattern, text)

    return [
        normalize_certificate(item)
        for item in matches
        if normalize_certificate(item)
    ]


# ============================================================
# MODULE 8: VERIFICATION
# ============================================================

def verify(name, dob, cert, text, entities):

    issues = []
    scores = {}

    # Name
    candidates = entities.get("PERSON", [])

    if not isinstance(candidates, list):
        candidates = [str(candidates)]

    candidates = candidates + [text]

    name_score = max(
        [
            fuzz.partial_ratio(
                normalize(name),
                normalize(candidate)
            )
            for candidate in candidates
            if candidate
        ],
        default=0
    )

    scores["Name"] = name_score

    if name_score < 80:
        issues.append("Candidate name mismatch or not found.")

    # DOB
    expected_dob = normalize_date(dob)

    actual_dates = extract_dates(text)

    dob_score = (
        100
        if expected_dob and expected_dob in actual_dates
        else 0
    )

    scores["Date of Birth"] = dob_score

    if dob_score == 0:
        issues.append("Date of birth mismatch or not found.")

    # Certificate number
    expected_cert = normalize_certificate(cert)

    actual_certs = extract_certificates(text)

    cert_score = (
        100
        if expected_cert and expected_cert in actual_certs
        else 0
    )

    scores["Certificate Number"] = cert_score

    if cert_score == 0:
        issues.append("Certificate number mismatch or not found.")

    return issues, scores


# ============================================================
# MODULE 9: CACHED DOCUMENT PROCESSING
# ============================================================

@st.cache_data(show_spinner=False, max_entries=3)
def process_document(file_bytes):

    original, processed = preprocess_image(file_bytes)

    raw_text = extract_text(processed)

    formatted_text = structure_text(raw_text)

    entities = extract_entities(formatted_text)

    # Convert images to displayable bytes
    success1, original_encoded = cv2.imencode(
        ".jpg",
        original
    )

    success2, processed_encoded = cv2.imencode(
        ".png",
        processed
    )

    if not success1 or not success2:
        raise ValueError("Image conversion failed.")

    return (
        formatted_text,
        entities,
        original_encoded.tobytes(),
        processed_encoded.tobytes()
    )


# ============================================================
# MODULE 10: SESSION STATE
# ============================================================

defaults = {
    "file_hash": None,
    "ocr_done": False,
    "raw_text": "",
    "entities": {},
    "original_image": None,
    "processed_image": None,
    "verification_result": None
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# MODULE 11: USER INTERFACE
# ============================================================

left, right = st.columns(
    [1, 1],
    gap="large"
)


# ---------------- LEFT PANEL -------------------------------

with left:

    with st.container(border=True):

        st.markdown("### 📤 Upload & Applicant Details")

        uploaded = st.file_uploader(
            "Upload Document",
            type=["png", "jpg", "jpeg"],
            help="Upload a certificate or marksheet."
        )

        name = st.text_input(
            "Candidate Name",
            placeholder="Enter candidate name"
        )

        dob = st.text_input(
            "Date of Birth (DD/MM/YYYY)",
            placeholder="DD/MM/YYYY"
        )

        cert = st.text_input(
            "Certificate Number (8 digits)",
            placeholder="Enter 8-digit number",
            max_chars=8
        )

        valid_inputs = (
            bool(name.strip())
            and bool(normalize_date(dob))
            and bool(re.fullmatch(r"\d{8}", cert.strip()))
        )

        check_clicked = st.button(
            "🔍 Check",
            disabled=not valid_inputs or not st.session_state.ocr_done,
            width="stretch"
        )


# ============================================================
# MODULE 12: AUTOMATIC OCR
# ============================================================

if uploaded is not None:

    file_bytes = uploaded.getvalue()

    current_hash = hashlib.sha256(
        file_bytes
    ).hexdigest()

    # Reset when a new file is uploaded
    if current_hash != st.session_state.file_hash:

        st.session_state.file_hash = current_hash
        st.session_state.ocr_done = False
        st.session_state.raw_text = ""
        st.session_state.entities = {}
        st.session_state.original_image = None
        st.session_state.processed_image = None
        st.session_state.verification_result = None

    # Run OCR only once per uploaded document
    if not st.session_state.ocr_done:

        try:

            with st.spinner(
                "Loading OCR model and extracting certificate information..."
            ):

                (
                    text,
                    entities,
                    original_image,
                    processed_image
                ) = process_document(file_bytes)

                st.session_state.raw_text = text
                st.session_state.entities = entities
                st.session_state.original_image = original_image
                st.session_state.processed_image = processed_image
                st.session_state.ocr_done = True

        except Exception as error:

            st.error(
                f"Document processing failed: {error}"
            )


# ============================================================
# MODULE 13: RIGHT PANEL
# ============================================================

with right:

    if uploaded is None:

        with st.container(border=True):

            st.info(
                "Upload a certificate to start automatic extraction."
            )

    elif st.session_state.ocr_done:

        # Verification card
        with st.container(border=True):

            st.markdown("### 🔍 Verification Result")

            if check_clicked:

                issues, scores = verify(
                    name,
                    dob,
                    cert,
                    st.session_state.raw_text,
                    st.session_state.entities
                )

                st.session_state.verification_result = (
                    issues,
                    scores
                )

            result = st.session_state.verification_result

            if result is None:

                st.success("Certificate extracted successfully!")

                st.info(
                    "Enter applicant details and click Check to verify."
                )

            else:

                issues, scores = result

                if issues:

                    st.warning(
                        "Human-in-the-loop review required"
                    )

                    for issue in issues:
                        st.write("• " + issue)

                else:

                    st.success(
                        "Document verified successfully!"
                    )

                st.markdown("#### Confidence Scores")

                for field, score in scores.items():

                    st.write(
                        f"**{field}: {score:.1f}%**"
                    )

                    st.progress(
                        int(max(0, min(score, 100)))
                    )

        # Original image
        with st.container(border=True):

            st.markdown("### 📄 Original Certificate")

            st.image(
                st.session_state.original_image,
                width="stretch"
            )

        # Processed image
        with st.container(border=True):

            st.markdown("### 🖼 OCR Input (Preprocessed Image)")

            st.image(
                st.session_state.processed_image,
                width="stretch"
            )

        # Extracted information
        with st.container(border=True):

            st.markdown("### 📑 Extracted Information")

            st.json(
                st.session_state.entities
            )

            with st.expander("View Complete OCR Text"):

                st.text(
                    st.session_state.raw_text
                )

    else:

        st.info("Preparing your certificate...")


# ============================================================
# MODULE 14: FOOTER
# ============================================================

st.divider()

st.caption(
    "Intelligent Document Verification System | "
    "EasyOCR • OpenCV • spaCy • RapidFuzz"
)
