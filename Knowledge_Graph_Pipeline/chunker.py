import spacy


# Lightweight English pipeline.
# Install once:
# pip install spacy
# python -m spacy download en_core_web_sm

nlp = spacy.load("en_core_web_sm")


def split_into_chunks(
    text,
    target_words=700,
    max_words=900,
    overlap_sentences=1
):
    """
    Split text into context-preserving chunks.

    Returns:
        list[str]: Array of text chunks.
    """

    if not text or not text.strip():
        return []

    # --------------------------------------------------------
    # Sentence detection
    # --------------------------------------------------------

    doc = nlp(text.strip())

    sentences = [
        sent.text.strip()
        for sent in doc.sents
        if sent.text.strip()
    ]

    if not sentences:
        return []

    chunks = []
    current_sentences = []
    current_words = 0

    i = 0

    while i < len(sentences):

        sentence = sentences[i]
        sentence_words = len(sentence.split())

        # ----------------------------------------------------
        # Handle unusually long single sentence
        # ----------------------------------------------------

        if sentence_words > max_words:

            # Flush current chunk first
            if current_sentences:
                chunks.append(
                    " ".join(current_sentences)
                )

                # Keep overlap for next chunk
                current_sentences = current_sentences[
                    -overlap_sentences:
                ]

                current_words = sum(
                    len(s.split())
                    for s in current_sentences
                )

            # Split the long sentence by spaCy tokens.
            # This is only a fallback for extremely long
            # sentences that cannot fit into one chunk.
            words = sentence.split()

            start = 0

            while start < len(words):

                end = min(
                    start + max_words,
                    len(words)
                )

                long_chunk = " ".join(
                    words[start:end]
                )

                chunks.append(long_chunk)

                # Small word overlap for this exceptional case
                if end < len(words):
                    start = max(
                        end - 50,
                        start + 1
                    )
                else:
                    start = end

            i += 1
            continue

        # ----------------------------------------------------
        # Normal sentence
        # ----------------------------------------------------

        # Would adding this sentence exceed the hard limit?
        if (
            current_sentences
            and current_words + sentence_words > max_words
        ):

            chunks.append(
                " ".join(current_sentences)
            )

            # Keep the last sentence(s) as overlap
            current_sentences = current_sentences[
                -overlap_sentences:
            ]

            current_words = sum(
                len(s.split())
                for s in current_sentences
            )

        current_sentences.append(sentence)
        current_words += sentence_words

        # ----------------------------------------------------
        # Target reached
        #
        # We don't immediately cut at target_words.
        # We wait for the next natural sentence boundary.
        # ----------------------------------------------------

        if current_words >= target_words:

            chunks.append(
                " ".join(current_sentences)
            )

            current_sentences = current_sentences[
                -overlap_sentences:
            ]

            current_words = sum(
                len(s.split())
                for s in current_sentences
            )

        i += 1

    # --------------------------------------------------------
    # Remaining sentences
    # --------------------------------------------------------

    if current_sentences:

        final_chunk = " ".join(current_sentences)

        # Avoid adding a chunk containing only overlap
        if not chunks or final_chunk != chunks[-1]:
            chunks.append(final_chunk)

    return chunks


# ============================================================
# Test
# ============================================================

if __name__ == "__main__":

    text = """
    Rohan Mehta, a 52-year-old software engineer from New Delhi, was admitted to CityCare Hospital on 12 August 2026 after experiencing severe chest pain and shortness of breath. His emergency contact is his wife, Neha Mehta. During admission, Rohan reported that he had been diagnosed with hypertension in 2021 and had been taking amlodipine 5 mg once daily. During the initial examination, Dr. Arjun Kapoor recorded Rohan Mehta's blood pressure as 168/102 mmHg and heart rate as 104 beats per minute. An electrocardiogram showed ST-segment abnormalities, and the emergency physician suspected acute coronary syndrome. Blood tests were ordered to measure cardiac biomarkers, including troponin. The laboratory reported that Rohan's troponin-I level was significantly elevated. His lipid profile also showed high LDL cholesterol and triglycerides. Based on the symptoms, ECG findings, and elevated troponin, Dr. Kapoor referred him to the cardiology department for further evaluation. Dr. Priya Sharma, a cardiologist at CityCare Hospital, performed an echocardiogram on Rohan. The examination showed reduced left ventricular function with an estimated ejection fraction of 42 percent. Dr. Sharma concluded that Rohan was likely suffering from acute coronary syndrome and recommended coronary angiography. Coronary angiography revealed significant narrowing in the left anterior descending coronary artery. Rohan subsequently underwent percutaneous coronary intervention, during which Dr. Priya Sharma placed a drug-eluting stent in the affected artery. The procedure was completed without complications. After the procedure, Rohan was prescribed aspirin 75 mg once daily, clopidogrel 75 mg once daily, atorvastatin 40 mg once daily, and continued amlodipine 5 mg once daily. Dr. Sharma explained that aspirin and clopidogrel were prescribed to reduce the risk of stent thrombosis, while atorvastatin was intended to reduce LDL cholesterol. A review of Rohan's older medical records showed that he had been diagnosed with hypertension at Metro Health Clinic in 2021. His previous physician, Dr. Sanjay Rao, had prescribed amlodipine at that time. The records also showed that Rohan had a family history of coronary artery disease because his father, Mahesh Mehta, had suffered a myocardial infarction at the age of 61. Rohan was discharged from CityCare Hospital on 16 August 2026 and was instructed to return for a cardiology follow-up after four weeks. Dr. Priya Sharma advised him to monitor his blood pressure regularly, follow a low-saturated-fat diet, and participate in a cardiac rehabilitation program. His wife Neha was also educated about recognizing symptoms that could indicate another cardiac event. On 14 September 2026, Rohan returned to CityCare Hospital for his scheduled follow-up with Dr. Priya Sharma. His blood pressure had decreased to 132/84 mmHg, and he reported no further episodes of chest pain. A repeat lipid profile showed that his LDL cholesterol had decreased after starting atorvastatin. Dr. Sharma recommended continuing his current medications. In November 2026, Rohan contacted CityCare Hospital after experiencing dizziness and unusual fatigue. The cardiology team reviewed his medication history and ordered blood tests and an ECG. The ECG showed no new ischemic changes, while his blood pressure was 108/68 mmHg. Dr. Sharma suspected that his symptoms could be related to low blood pressure and advised him to monitor his readings before making any changes to his medication.
    """

    chunks = split_into_chunks(text)

    for i, chunk in enumerate(chunks, start=1):

        print(f"\n===== CHUNK {i} =====")
        print(chunk)

    print("\nTotal chunks:", len(chunks))