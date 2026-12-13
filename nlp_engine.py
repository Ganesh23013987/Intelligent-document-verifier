
import spacy


try:
    nlp = spacy.load("en_core_web_sm")
except OSError:
    nlp = None


def extract_entities(text):

    entities = {
        "PERSON": []
    }

    if not text or nlp is None:
        return entities

    doc = nlp(text)

    for entity in doc.ents:

        if entity.label_ == "PERSON":

            name = entity.text.strip()

            if name and name not in entities["PERSON"]:
                entities["PERSON"].append(name)

    return entities
