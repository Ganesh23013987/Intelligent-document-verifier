
# ============================================================
# INTELLIGENT DOCUMENT VERIFICATION SYSTEM
# Single File Application
# EasyOCR + OpenCV + spaCy + RapidFuzz + Streamlit
# ============================================================

# -------------------- 1. IMPORTS ----------------------------

import os
import re
import io
import warnings
import hashlib
from datetime import datetime

# Suppress CPU-related PyTorch warnings
warnings.filterwarnings(
    "ignore",
    message=r".*pin_memory.*",
    category=UserWarning
)

warnings.filterwarnings(
    "ignore",
    message=r".*torch\.quantize_per_tensor.*",
    category=UserWarning
)

import streamlit as st
import easyocr
import cv2
import numpy as np
import spacy

from PIL import Image
from rapidfuzz import fuzz


# -------------------- 2. PAGE CONFIGURATION -----------------

st.set_page_config(
    page_title="Intelligent Document Verification",
    page_icon="📄",
    layout="wide"
)


# -------------------- 3. CUSTOM CSS -------------------------

st.markdown("""
<style>

.stApp {
    background-color: #0e1117;
    color: #e5e7eb;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
    max-width: 1400px;
}

.card {
    background: #161b22;
    padding: 1.5rem;
    border-radius: 14px;
    border: 1px solid #252d3a;
    margin-bottom: 1.5rem;
}

.section-title {
    font-size: 20px;
    font-weight: 600;
    color: #f1f5f9;
    margin-bottom: 15px;
}

.badge-success {
    background: #064e3b;
    color: #a7f3d0;
    padding: 7px 14px;
    border-radius: 20px;
}

.badge-warning {
    background: #78350f;
    color: #fde68a;
    padding: 7px 14px;
    border-radius: 20px;
}

div[data-testid="stTextInput"] input {
    background-color: #252a34;
    color: white;
    border-radius: 7px;
}

div[data-testid="stButton"] button {
    background: #202938;
    color: white;
    border: 1px solid #39465a;
    border-radius: 7px;
    font-weight: 600;
}

div[data-testid="stButton"] button:hover {
    background: #334155;
    color: white;
}

</style>
""", unsafe_allow_html=True)


# -------------------- 4. HEADER -----------------------------

st.markdown(
    "## 📄 Intelligent Document Verification System"
)

st.markdown("---")


# ============================================================
# MODULE 1: IMAGE PREPROCESSING
# Previously: preprocess.py
# ============================================================

def preprocess_for_ocr(image):

    if image is None:
        raise ValueError("Unable to read uploaded image.")

    height, width = image.shape[:2]

    max_dimension = 1800

    if max(height, width) > max_dimension:

        scale = max_dimension / max(height, width)

        image = cv2.resize(
            image,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA
        )

    # Convert to grayscale
    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    # Improve contrast
    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    # Denoising
    denoised = cv2.GaussianBlur(
        enhanced,
        (3, 3),
        0
    )

    # Convert to RGB for EasyOCR
    processed = cv2.cvtColor(
        denoised,
        cv2.COLOR_GRAY2RGB
    )

    return processed


# ============================================================
# MODULE 2: OCR ENGINE
# Previously: ocr_engine.py
# ============================================================

@st.cache_resource(show_spinner=False)
def get_ocr_reader():

    return easyocr.Reader(
        ["en"],
        gpu=False,
        verbose=False
    )


def extract_text(image):

    reader = get_ocr_reader()

    results = reader.readtext(
        image,
        detail=0,
        paragraph=False
    )

    return "\n".join(
        str(line) for line in results
    )


# ============================================================
# MODULE 3: TEXT STRUCTURING
# Previously: structure.py
# ============================================================

def structure_text(text):

    if isinstance(text, (list, tuple)):

        text = "\n".join(
            str(item) for item in text
        )

    if not isinstance(text, str):
        text = str(text)

    lines = []

    for line in text.splitlines():

        line = re.sub(
            r"\s+",
            " ",
            line
        ).strip()

        if line:
            lines.append(line)

    return "\n".join(lines)


# ============================================================
# MODULE 4: TEXT NORMALIZATION
# Previously: utils.py
# ============================================================

def normalize(text):

    if not text:
        return ""

    text = str(text).upper()

    text = re.sub(
        r"[^A-Z0-9 ]",
        " ",
        text
    )

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


# ============================================================
# MODULE 5: NLP ENTITY EXTRACTION
# Previously: nlp_engine.py
# ============================================================

@st.cache_resource(show_spinner=False)
def load_spacy_model():

    try:
        return spacy.load("en_core_web_sm")

    except OSError:
        return None


def extract_entities(text):

    entities = {
        "PERSON": []
    }

    if not text:
        return entities

    nlp = load_spacy_model()

    if nlp is None:
        return entities

    doc = nlp(text)

    for entity in doc.ents:

        if entity.label_ == "PERSON":

            person = entity.text.strip()

            if person and person not in entities["PERSON"]:
                entities["PERSON"].append(person)

    return entities


# ============================================================
# MODULE 6: DOCUMENT VERIFICATION
# Previously: verify.py
# ============================================================

def confidence_name(name, text):

    return fuzz.partial_ratio(
        normalize(name),
        normalize(text)
    )


def normalize_date(date):

    if not date:
        return ""

    date = str(date).strip()

    date = re.sub(
        r"\s*([/.-])\s*",
        r"\1",
        date
    )

    date = date.replace(".", "/").replace("-", "/")

    parts = date.split("/")

    if len(parts) != 3:
        return ""

    day, month, year = parts

    if not (
        day.isdigit()
        and month.isdigit()
        and year.isdigit()
        and len(year) == 4
    ):
        return ""

    try:

        parsed = datetime(
            int(year),
            int(month),
            int(day)
        )

        return parsed.strftime("%d/%m/%Y")

    except ValueError:

        return ""


def extract_dates(text):

    pattern = (
        r"\b\d{1,2}\s*[/.-]\s*"
        r"\d{1,2}\s*[/.-]\s*\d{4}\b"
    )

    dates = re.findall(pattern, text)

    return [
        normalize_date(date)
        for date in dates
        if normalize_date(date)
    ]


def normalize_certificate(number):

    number = re.sub(
        r"[\s-]",
        "",
        str(number)
    )

    if re.fullmatch(r"\d{8}", number):
        return number

    return ""


def extract_certificate_numbers(text):

    pattern = r"(?<!\d)\d(?:[\s-]*\d){7}(?!\d)"

    numbers = re.findall(pattern, text)

    return [
        normalize_certificate(number)
        for number in numbers
        if normalize_certificate(number)
    ]


def verify(form_data, extracted_entities, full_text=""):

    issues = []
    confidence = {}

    # NAME VERIFICATION
    name = form_data.get("name", "").strip()

    names = extracted_entities.get("PERSON", [])

    if not isinstance(names, list):
        names = [str(names)]

    candidates = names + [full_text]

    name_scores = [
        confidence_name(name, candidate)
        for candidate in candidates
        if candidate and candidate.strip()
    ]

    name_conf = max(name_scores, default=0)

    confidence["Name"] = name_conf

    if name_conf < 80:
        issues.append(
            "Candidate name mismatch or low confidence."
        )

    # DATE OF BIRTH VERIFICATION
    dob = normalize_date(
        form_data.get("dob", "")
    )

    extracted_dobs = extract_dates(full_text)

    dob_conf = (
        100 if dob and dob in extracted_dobs else 0
    )

    confidence["Date of Birth"] = dob_conf

    if dob_conf == 0:
        issues.append(
            "Date of birth mismatch or not found."
        )

    # CERTIFICATE NUMBER VERIFICATION
    cert = normalize_certificate(
        form_data.get("certificate_no", "")
    )

    extracted_certs = extract_certificate_numbers(
        full_text
    )

    cert_conf = (
        100 if cert and cert in extracted_certs else 0
    )

    confidence["Certificate Number"] = cert_conf

    if cert_conf == 0:
        issues.append(
            "Certificate number mismatch or not found."
        )

    return issues, confidence


# ============================================================
# MODULE 7: COMPLETE DOCUMENT PROCESSING
# ============================================================

@st.cache_data(show_spinner=False)
def process_document(file_bytes):

    # Decode uploaded image
    image_array = np.frombuffer(
        file_bytes,
        dtype=np.uint8
    )

    original = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if original is None:
        raise ValueError("Invalid uploaded image.")

    # Preprocessing
    processed = preprocess_for_ocr(original)

    # OCR extraction
    raw_text = extract_text(processed)

    # Structure text
    formatted_text = structure_text(raw_text)

    # Entity extraction
    entities = extract_entities(formatted_text)

    # Encode processed image for display
    success, encoded = cv2.imencode(
        ".png",
        processed
    )

    if not success:
        raise ValueError("Unable to encode processed image.")

    return (
        formatted_text,
        entities,
        encoded.tobytes()
    )


# ============================================================
# MODULE 8: SESSION STATE
# ============================================================

defaults = {
    "ocr_done": False,
    "raw_text": "",
    "entities": {},
    "processed_image": None,
    "file_hash": None,
    "verification_result": None
}

for key, value in defaults.items():

    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# MODULE 9: USER INTERFACE
# ============================================================

left, right = st.columns(
    [1, 1],
    gap="large"
)


# -------------------- LEFT PANEL ----------------------------

with left:

    st.markdown(
        '<div class="card">',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="section-title">'
        '📤 Upload & Applicant Details'
        '</div>',
        unsafe_allow_html=True
    )

    uploaded = st.file_uploader(
        "Upload Document",
        type=["png", "jpg", "jpeg"]
    )

    if uploaded:

        st.image(
            uploaded,
            caption="Original Uploaded Certificate",
            width="stretch"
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
        placeholder="Enter certificate number",
        max_chars=8
    )

    valid_inputs = (
        bool(name.strip())
        and bool(re.fullmatch(
            r"\d{2}/\d{2}/\d{4}",
            dob.strip()
        ))
        and bool(re.fullmatch(
            r"\d{8}",
            cert.strip()
        ))
    )

    check_clicked = st.button(
        "🔍 Check",
        disabled=not valid_inputs,
        width="stretch"
    )

    if not valid_inputs:

        st.info(
            "Enter valid Name, DOB and 8-digit Certificate Number."
        )

    st.markdown(
        '</div>',
        unsafe_allow_html=True
    )


# ============================================================
# MODULE 10: AUTOMATIC OCR AFTER UPLOAD
# ============================================================

if uploaded is not None:

    file_bytes = uploaded.getvalue()

    current_hash = hashlib.md5(
        file_bytes
    ).hexdigest()

    # Reset for a new document
    if current_hash != st.session_state.file_hash:

        st.session_state.file_hash = current_hash
        st.session_state.ocr_done = False
        st.session_state.raw_text = ""
        st.session_state.entities = {}
        st.session_state.processed_image = None
        st.session_state.verification_result = None

    if not st.session_state.ocr_done:

        try:

            with st.spinner(
                "Extracting certificate information using EasyOCR..."
            ):

                (
                    extracted_text,
                    entities,
                    processed_image
                ) = process_document(file_bytes)

                st.session_state.raw_text = extracted_text
                st.session_state.entities = entities
                st.session_state.processed_image = processed_image
                st.session_state.ocr_done = True

        except Exception as error:

            st.error(
                f"OCR processing error: {error}"
            )


# ============================================================
# MODULE 11: VERIFICATION RESULTS
# ============================================================

with right:

    if uploaded is None:

        st.info(
            "Upload a certificate to start automatic extraction."
        )

    elif st.session_state.ocr_done:

        st.markdown(
            '<div class="card">',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-title">'
            '🔍 Verification Result'
            '</div>',
            unsafe_allow_html=True
        )

        if check_clicked:

            form_data = {
                "name": name.strip(),
                "dob": dob.strip(),
                "certificate_no": cert.strip()
            }

            issues, confidence = verify(
                form_data,
                st.session_state.entities,
                st.session_state.raw_text
            )

            st.session_state.verification_result = (
                issues,
                confidence
            )

        result = st.session_state.verification_result

        if result is not None:

            issues, confidence = result

            if issues:

                st.markdown(
                    '<span class="badge-warning">'
                    'Human-in-the-loop review required'
                    '</span>',
                    unsafe_allow_html=True
                )

                for issue in issues:
                    st.write(f"• {issue}")

            else:

                st.markdown(
                    '<span class="badge-success">'
                    'Document verified successfully'
                    '</span>',
                    unsafe_allow_html=True
                )

            st.markdown("### Confidence Scores")

            for field, score in confidence.items():

                st.write(
                    f"**{field}: {score:.1f}%**"
                )

                st.progress(
                    int(max(0, min(score, 100)))
                )

        else:

            st.success("Certificate extracted successfully!")

            st.info(
                "Enter applicant details and click Check to verify."
            )

        st.markdown(
            '</div>',
            unsafe_allow_html=True
        )

        # PROCESSED IMAGE
        if st.session_state.processed_image:

            st.markdown(
                '<div class="card">',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="section-title">'
                '🖼 OCR Input (Preprocessed Image)'
                '</div>',
                unsafe_allow_html=True
            )

            st.image(
                st.session_state.processed_image,
                width="stretch"
            )

            st.markdown(
                '</div>',
                unsafe_allow_html=True
            )

        # EXTRACTED INFORMATION
        st.markdown(
            '<div class="card">',
            unsafe_allow_html=True
        )

        st.markdown(
            '<div class="section-title">'
            '📑 Extracted Information'
            '</div>',
            unsafe_allow_html=True
        )

        st.json(
            st.session_state.entities
        )

        with st.expander("View Complete OCR Text"):

            st.text(
                st.session_state.raw_text
            )

        st.markdown(
            '</div>',
            unsafe_allow_html=True
        )

    else:

        st.info("Processing certificate...")


# ============================================================
# MODULE 12: FOOTER
# ============================================================

st.markdown("---")

st.caption(
    "Intelligent Document Verification System | "
    "EasyOCR • OpenCV • spaCy • RapidFuzz"
)
