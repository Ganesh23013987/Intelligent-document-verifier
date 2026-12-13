
import re
from rapidfuzz import fuzz

from utils import normalize


def confidence_name(name, text):

    return fuzz.partial_ratio(
        normalize(name),
        normalize(text)
    )


def extract_dates(text):

    return re.findall(
        r"\b\d{2}[\/\-.]\d{2}[\/\-.]\d{4}\b",
        text
    )


def normalize_date(date):

    if not date:
        return ""

    date = re.sub(r"[.-]", "/", date.strip())

    parts = date.split("/")

    if len(parts) != 3:
        return ""

    day, month, year = parts

    if not (day.isdigit() and month.isdigit() and year.isdigit()):
        return ""

    if len(day) != 2 or len(month) != 2 or len(year) != 4:
        return ""

    return f"{day}/{month}/{year}"


def extract_certificate_numbers(text):

    return re.findall(
        r"\b\d{8}\b",
        text
    )


def verify(form_data, extracted_entities, full_text=""):

    issues = []
    confidence = {}

    # NAME VERIFICATION
    name = form_data.get("name", "").strip()

    name_candidates = (
        extracted_entities.get("PERSON", [])
        + [full_text]
    )

    name_scores = [
        confidence_name(name, candidate)
        for candidate in name_candidates
        if candidate and candidate.strip()
    ] if name else [0]

    name_conf = max(name_scores, default=0)

    confidence["Name"] = name_conf

    if name_conf < 80:
        issues.append(
            "Candidate name mismatch or low confidence"
        )

    # DOB VERIFICATION
    dob = normalize_date(form_data.get("dob", ""))

    extracted_dobs = [
        normalize_date(date)
        for date in extract_dates(full_text)
    ]

    dob_conf = (
        100 if dob and dob in extracted_dobs else 0
    )

    confidence["Date of Birth"] = dob_conf

    if dob_conf == 0:
        issues.append(
            "Date of birth mismatch or not found"
        )

    # CERTIFICATE NUMBER VERIFICATION
    cert = form_data.get("certificate_no", "").strip()

    extracted_certs = extract_certificate_numbers(
        full_text
    )

    cert_conf = (
        100 if cert and cert in extracted_certs else 0
    )

    confidence["Certificate Number"] = cert_conf

    if cert_conf == 0:
        issues.append(
            "Certificate number mismatch or not found"
        )

    # FINAL RESULT
    confidence["Overall Status"] = (
        "Verified" if not issues else "Needs Review"
    )

    return issues, confidence
