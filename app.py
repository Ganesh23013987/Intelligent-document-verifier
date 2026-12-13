
import streamlit as st
import tempfile
import os

from PIL import Image
from io import BytesIO

from ocr_engine import extract_text
from structure import structure_text
from nlp_engine import extract_entities
from verify import verify


st.set_page_config(
    page_title="Intelligent Document Verification",
    page_icon="📄",
    layout="wide"
)

st.title("Intelligent Document Verification System")

st.write(
    "Upload a marksheet and enter candidate details "
    "to verify the information."
)

# SESSION STATE
if "result" not in st.session_state:
    st.session_state.result = None

if "uploaded_image" not in st.session_state:
    st.session_state.uploaded_image = None

if "extracted_text" not in st.session_state:
    st.session_state.extracted_text = ""

if "entities" not in st.session_state:
    st.session_state.entities = {}

# TWO-COLUMN LAYOUT
left, right = st.columns([1, 1], gap="large")

with left:

    st.subheader("Candidate Details")

    uploaded_file = st.file_uploader(
        "Upload Marksheet",
        type=["png", "jpg", "jpeg"]
    )

    name = st.text_input(
        "Candidate Name",
        placeholder="Enter candidate name"
    )

    dob = st.text_input(
        "Date of Birth (DD/MM/YYYY)",
        placeholder="DD/MM/YYYY"
    )

    certificate_no = st.text_input(
        "Certificate Number",
        placeholder="Enter 8-digit certificate number"
    )

    check_button = st.button(
        "Check Document",
        type="primary",
        use_container_width=True
    )

    if check_button:

        if not uploaded_file:
            st.error("Please upload a marksheet.")

        elif not name.strip() or not dob.strip() or not certificate_no.strip():
            st.error("Please enter all candidate details.")

        elif not certificate_no.strip().isdigit() or len(certificate_no.strip()) != 8:
            st.error("Certificate number must contain exactly 8 digits.")

        else:

            try:
                with st.spinner("Processing document..."):

                    image_bytes = uploaded_file.getvalue()

                    # Validate image
                    image = Image.open(
                        BytesIO(image_bytes)
                    ).convert("RGB")

                    # Temporary image file for OCR
                    temp_path = None

                    try:
                        with tempfile.NamedTemporaryFile(
                            suffix=".png",
                            delete=False
                        ) as temp_file:

                            temp_file.write(image_bytes)
                            temp_path = temp_file.name

                        # OCR
                        raw_text = extract_text(temp_path)

                    finally:
                        if temp_path and os.path.exists(temp_path):
                            os.remove(temp_path)

                    # Text organization
                    organized_text = structure_text(raw_text)

                    # NLP entity extraction
                    entities = extract_entities(organized_text)

                    # Verification
                    form_data = {
                        "name": name.strip(),
                        "dob": dob.strip(),
                        "certificate_no": certificate_no.strip()
                    }

                    issues, confidence = verify(
                        form_data,
                        entities,
                        organized_text
                    )

                    # Save results
                    st.session_state.result = {
                        "issues": issues,
                        "confidence": confidence
                    }

                    st.session_state.uploaded_image = image_bytes
                    st.session_state.extracted_text = organized_text
                    st.session_state.entities = entities

            except Exception as error:
                st.session_state.result = None
                st.error(f"Document processing failed: {error}")


with right:

    st.subheader("Verification Result")

    if st.session_state.result:

        result = st.session_state.result
        confidence = result["confidence"]
        issues = result["issues"]

        if confidence["Overall Status"] == "Verified":

            st.success("Document Details Verified")

        else:

            st.warning("Document Needs Review")

        st.write("### Verification Confidence")

        for field in [
            "Name",
            "Date of Birth",
            "Certificate Number"
        ]:

            score = confidence[field]

            st.write(f"**{field}: {score}%**")
            st.progress(score / 100)

        if issues:

            st.write("### Verification Issues")

            for issue in issues:
                st.warning(issue)

        # Original image directly below results
        st.divider()

        st.write("### Uploaded Original Marksheet")

        st.image(
            st.session_state.uploaded_image,
            use_container_width=True
        )

        # Extracted information
        with st.expander("View Extracted Information"):

            st.write("**Detected Person Names**")

            st.write(
                st.session_state.entities.get("PERSON", [])
            )

            st.write("**Extracted OCR Text**")

            st.text(st.session_state.extracted_text)

    else:

        st.info(
            "Upload a marksheet and enter candidate details "
            "to view the verification result."
        )
