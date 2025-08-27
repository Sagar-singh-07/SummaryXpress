import spacy

def perform_ner(transcription):
    # Load the small English model
    nlp = spacy.load("en_core_web_sm")

    # Process the transcription
    doc = nlp(transcription)

    # Extract entities (text and label)
    entities = [(entity.text, entity.label_) for entity in doc.ents]

    # Remove duplicates
    unique_entities = list(set(entities))

    # Print and return
    print("\n✅ Extracted Entities:")
    for entity in unique_entities:
        print(f"Entity: {entity[0]}, Label: {entity[1]}")
    return unique_entities
