
import streamlit as st
import easyocr
import cv2
import numpy as np
import re
import hashlib

from PIL import Image
from rapidfuzz import fuzz
from datetime import datetime


# --------------------------------------------------
# PAGE CONFIG
# --------------------------------------------------

st.set_page_config(
    page_title="Intelligent Document Verification",
    page_icon="📄",
    layout="wide"
)


# --------------------------------------------------
# CUSTOM CSS
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background: #0e1117;
    color: #f1f5f9;
}

.block-container {
    max-width: 1400px;
    padding-top: 2rem;
}

h1, h2, h3, p, label {
    color: #f1f5f9 !important;
}

div[data-testid="stTextInput"] input {
    background: #252a34 !important;
    color: white !important;
    border: 1px solid #475569;
    border-radius: 8px;
}

div[data-testid="stTextInput"] input::placeholder {
    color: #aab4c3 !important;
}

div[data-testid="stFileUploader"] {
    background: #161b22;
    border-radius: 10px;
    padding: 10px;
}

div[data-testid="stButton"] button {
    background: #2563eb;
    color: white !important;
    border-radius: 8px;
    border: none;
}

div[data-testid="stAlert"] p {
    color: #1e3a8a !important;
}

</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# HEADER
# --------------------------------------------------

st.title("📄 Intelligent Document Verification System")

st.caption(
    "Automated certificate extraction and verification"
)

st.divider()


# --------------------------------------------------
# EASY OCR READER
# --------------------------------------------------

@st.cache_resource(show_spinner=False)
def load_ocr():

    return easyocr.Reader(
        ["en"],
        gpu=False,
        verbose=False
    )


# --------------------------------------------------
# IMAGE PREPROCESSING
# --------------------------------------------------

def preprocess_image(file_bytes):

    array = np.frombuffer(
        file_bytes,
        np.uint8
    )

    image = cv2.imdecode(
        array,
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError("Invalid certificate image")

    height, width = image.shape[:2]

    max_dimension = 1200

    if max(height, width) > max_dimension:

        scale = max_dimension / max(height, width)

        image = cv2.resize(
            image,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA
        )

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    processed = clahe.apply(gray)

    return image, processed


# --------------------------------------------------
# OCR EXTRACTION
# --------------------------------------------------

def extract_text(image):

    reader = load_ocr()

    results = reader.readtext(
        image,
        detail=0,
        paragraph=False,
        batch_size=1
    )

    return "\n".join(
        str(item) for item in results
    )


# --------------------------------------------------
# TEXT STRUCTURING
# --------------------------------------------------

def structure_text(text):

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


# --------------------------------------------------
# NORMALIZATION
# --------------------------------------------------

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

    value = value.replace("-", "/")
    value = value.replace(".", "/")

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


# --------------------------------------------------
# EXTRACT DATES AND CERTIFICATE NUMBERS
# --------------------------------------------------

def extract_dates(text):

    pattern = (
        r"\b\d{1,2}\s*[/.-]\s*"
        r"\d{1,2}\s*[/.-]\s*\d{4}\b"
    )

    matches = re.findall(
        pattern,
        text
    )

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

    matches = re.findall(
        pattern,
        text
    )

    return [
        normalize_certificate(item)
        for item in matches
        if normalize_certificate(item)
    ]


# --------------------------------------------------
# DOCUMENT VERIFICATION
# --------------------------------------------------

def verify(name, dob, cert, text):

    issues = []
    scores = {}

    # Name verification
    name_score = fuzz.partial_ratio(
        normalize(name),
        normalize(text)
    ) if name.strip() and text.strip() else 0

    scores["Name"] = name_score

    if name_score < 80:
        issues.append("Candidate name mismatch or not found")

    # DOB verification
    expected_dob = normalize_date(dob)

    dates = extract_dates(text)

    dob_score = (
        100
        if expected_dob and expected_dob in dates
        else 0
    )

    scores["Date of Birth"] = dob_score

    if dob_score == 0:
        issues.append("Date of birth mismatch or not found")

    # Certificate verification
    expected_cert = normalize_certificate(cert)

    certificates = extract_certificates(text)

    cert_score = (
        100
        if expected_cert and expected_cert in certificates
        else 0
    )

    scores["Certificate Number"] = cert_score

    if cert_score == 0:
        issues.append("Certificate number mismatch or not found")

    return issues, scores


# --------------------------------------------------
# CACHED DOCUMENT PROCESSING
# --------------------------------------------------

@st.cache_data(
    max_entries=2,
    show_spinner=False
)
def process_document(file_bytes):

    original, processed = preprocess_image(file_bytes)

    text = extract_text(processed)

    text = structure_text(text)

    success1, original_encoded = cv2.imencode(
        ".jpg",
        original
    )

    success2, processed_encoded = cv2.imencode(
        ".png",
        processed
    )

    if not success1 or not success2:
        raise ValueError("Image conversion failed")

    return (
        text,
        original_encoded.tobytes(),
        processed_encoded.tobytes()
    )


# --------------------------------------------------
# SESSION STATE
# --------------------------------------------------

if "file_hash" not in st.session_state:
    st.session_state.file_hash = None

if "ocr_done" not in st.session_state:
    st.session_state.ocr_done = False

if "raw_text" not in st.session_state:
    st.session_state.raw_text = ""

if "original_image" not in st.session_state:
    st.session_state.original_image = None

if "processed_image" not in st.session_state:
    st.session_state.processed_image = None

if "result" not in st.session_state:
    st.session_state.result = None


# --------------------------------------------------
# TWO COLUMN LAYOUT
# --------------------------------------------------

left, right = st.columns(
    [1, 1],
    gap="large"
)


# --------------------------------------------------
# LEFT PANEL
# --------------------------------------------------

with left:

    with st.container(border=True):

        st.subheader("📤 Upload & Applicant Details")

        uploaded = st.file_uploader(
            "Upload Document",
            type=["png", "jpg", "jpeg"],
            help="Upload a certificate or marksheet"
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
            max_chars=8,
            placeholder="Enter 8-digit number"
        )

        valid_inputs = (
            bool(name.strip())
            and bool(normalize_date(dob))
            and bool(re.fullmatch(r"\d{8}", cert.strip()))
        )

        check = st.button(
            "🔍 Check",
            disabled=not valid_inputs or not st.session_state.ocr_done,
            width="stretch"
        )


# --------------------------------------------------
# AUTOMATIC OCR AFTER UPLOAD
# --------------------------------------------------

if uploaded is not None:

    file_bytes = uploaded.getvalue()

    file_hash = hashlib.sha256(
        file_bytes
    ).hexdigest()

    if file_hash != st.session_state.file_hash:

        st.session_state.file_hash = file_hash
        st.session_state.ocr_done = False
        st.session_state.raw_text = ""
        st.session_state.result = None

    if not st.session_state.ocr_done:

        try:

            with st.spinner(
                "Extracting certificate information..."
            ):

                (
                    text,
                    original,
                    processed
                ) = process_document(file_bytes)

                st.session_state.raw_text = text

                st.session_state.original_image = original

                st.session_state.processed_image = processed

                st.session_state.ocr_done = True

        except Exception as error:

            st.error(
                f"OCR processing failed: {error}"
            )


# --------------------------------------------------
# RIGHT PANEL
# --------------------------------------------------

with right:

    if uploaded is None:

        with st.container(border=True):

            st.info(
                "Upload a certificate to start automatic extraction."
            )

    elif st.session_state.ocr_done:

        # Verification result
        with st.container(border=True):

            st.subheader("🔍 Verification Result")

            if check:

                st.session_state.result = verify(
                    name,
                    dob,
                    cert,
                    st.session_state.raw_text
                )

            if st.session_state.result is None:

                st.success(
                    "Certificate extracted successfully!"
                )

                st.info(
                    "Enter applicant details and click Check."
                )

            else:

                issues, scores = st.session_state.result

                if issues:

                    st.warning(
                        "Human review required"
                    )

                    for issue in issues:
                        st.write("•", issue)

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
                        int(score)
                    )

        # Original certificate
        with st.container(border=True):

            st.subheader("📄 Original Certificate")

            st.image(
                st.session_state.original_image,
                width="stretch"
            )

        # Processed certificate
        with st.container(border=True):

            st.subheader("🖼 OCR Input (Preprocessed Image)")

            st.image(
                st.session_state.processed_image,
                width="stretch"
            )

        # Extracted text
        with st.container(border=True):

            st.subheader("📑 Extracted Information")

            st.text_area(
                "OCR Extracted Text",
                st.session_state.raw_text,
                height=180
            )

    else:

        st.info(
            "Please wait while the certificate is processed."
        )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "Intelligent Document Verification System | "
    "EasyOCR • OpenCV • RapidFuzz"
)
