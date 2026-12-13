
import streamlit as st
import easyocr

from preprocess import preprocess_for_ocr


@st.cache_resource
def load_reader():
    return easyocr.Reader(
        ["en"],
        gpu=False,
        verbose=False
    )


reader = load_reader()


def extract_text(image_path):

    processed_image = preprocess_for_ocr(image_path)

    results = reader.readtext(
        processed_image,
        detail=0,
        paragraph=False,
        decoder="greedy"
    )

    extracted_text = "\n".join(
        text.strip()
        for text in results
        if text.strip()
    )

    return extracted_text
