
import streamlit as st
import fitz
import faiss
import numpy as np
import re

from sentence_transformers import SentenceTransformer
from groq import Groq

# --------------------------------
# 1. Streamlit Configuration
# --------------------------------

st.set_page_config(
    page_title="HR Policy Assistant",
    page_icon="📘",
    layout="wide"
)

st.title("📘 HR Policy Assistant")
st.write(
    "Upload your HR policy PDF and ask questions "
    "to get answers from your document."
)

# --------------------------------
# 2. Configuration
# --------------------------------

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
GROQ_MODEL = "openai/gpt-oss-20b"

CHUNK_SIZE = 900
CHUNK_OVERLAP = 150
TOP_K = 5

# --------------------------------
# 3. Load Embedding Model
# --------------------------------

@st.cache_resource
def load_embedding_model():

    return SentenceTransformer(EMBEDDING_MODEL)


# --------------------------------
# 4. Extract PDF Text
# --------------------------------

def extract_pdf_text(pdf_file):

    pdf_bytes = pdf_file.getvalue()

    document = fitz.open(
        stream=pdf_bytes,
        filetype="pdf"
    )

    pages = []

    for page_number, page in enumerate(document):

        text = page.get_text("text")

        text = re.sub(
            r"\s+",
            " ",
            text
        ).strip()

        if text:

            pages.append({
                "page": page_number + 1,
                "text": text
            })

    document.close()

    return pages


# --------------------------------
# 5. Text Chunking
# --------------------------------

def create_chunks(pages):

    chunks = []

    for page in pages:

        text = page["text"]

        start = 0

        while start < len(text):

            end = min(
                start + CHUNK_SIZE,
                len(text)
            )

            chunk_text = text[start:end].strip()

            if chunk_text:

                chunks.append({
                    "text": chunk_text,
                    "page": page["page"]
                })

            if end >= len(text):
                break

            start = end - CHUNK_OVERLAP

    return chunks


# --------------------------------
# 6. Generate Embeddings
# --------------------------------

def generate_embeddings(chunks, model):

    texts = [
        chunk["text"]
        for chunk in chunks
    ]

    embeddings = model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    return np.asarray(
        embeddings,
        dtype="float32"
    )


# --------------------------------
# 7. Build FAISS Index
# --------------------------------

def build_faiss_index(embeddings):

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    index.add(embeddings)

    return index


# --------------------------------
# 8. Retrieve Relevant Chunks
# --------------------------------

def retrieve_chunks(
    question,
    chunks,
    index,
    model
):

    question_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )

    question_embedding = np.asarray(
        question_embedding,
        dtype="float32"
    )

    k = min(TOP_K, len(chunks))

    scores, indices = index.search(
        question_embedding,
        k
    )

    results = []

    for score, idx in zip(
        scores[0],
        indices[0]
    ):

        if idx >= 0:

            results.append({
                "text": chunks[idx]["text"],
                "page": chunks[idx]["page"],
                "score": float(score)
            })

    return results


# --------------------------------
# 9. Generate Answer Using Groq
# --------------------------------

def generate_answer(
    question,
    retrieved_chunks,
    api_key
):

    client = Groq(api_key=api_key)

    context = ""

    for item in retrieved_chunks:

        context += (
            f"\n[PDF Page {item['page']}]\n"
            f"{item['text']}\n"
        )

    system_prompt = """
    You are an HR Policy Assistant.

    Answer questions using ONLY the supplied
    HR policy document context.

    Rules:

    1. Do not invent HR policies.
    2. Do not make assumptions.
    3. If information is missing, say:
       "This information was not found
       in the uploaded HR policy document."
    4. Provide clear and simple answers.
    5. Mention the relevant PDF page numbers.
    6. If the policy is unclear, recommend
       confirmation from the HR department.
    """

    user_prompt = f"""
    HR POLICY DOCUMENT CONTEXT:

    {context}

    EMPLOYEE QUESTION:

    {question}

    Answer based on the provided context.
    Include page references.
    """

    response = client.chat.completions.create(

        model=GROQ_MODEL,

        messages=[
            {
                "role": "system",
                "content": system_prompt
            },
            {
                "role": "user",
                "content": user_prompt
            }
        ],

        temperature=0.2,

        max_completion_tokens=1000
    )

    return response.choices[0].message.content


# --------------------------------
# 10. Session State
# --------------------------------

if "chunks" not in st.session_state:
    st.session_state.chunks = []

if "faiss_index" not in st.session_state:
    st.session_state.faiss_index = None

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []


# --------------------------------
# 11. Groq API Configuration
# --------------------------------

st.sidebar.header("Settings")

api_key = st.sidebar.text_input(
    "Groq API Key",
    type="password"
)

# Streamlit Cloud Secrets
try:

    api_key = (
        st.secrets.get("GROQ_API_KEY", "")
        or api_key
    )

except Exception:
    pass


# --------------------------------
# 12. PDF Upload
# --------------------------------

st.header("Step 1: Upload HR Policy PDF")

uploaded_file = st.file_uploader(
    "Choose your HR policy document",
    type=["pdf"]
)

if uploaded_file is not None:

    if st.button(
        "Process PDF",
        type="primary"
    ):

        try:

            with st.spinner(
                "Extracting and processing PDF..."
            ):

                pages = extract_pdf_text(
                    uploaded_file
                )

                if not pages:

                    st.error(
                        "No readable text found. "
                        "The PDF may be scanned."
                    )

                else:

                    chunks = create_chunks(pages)

                    if not chunks:

                        st.error(
                            "No text chunks were generated."
                        )

                    else:

                        model = load_embedding_model()

                        embeddings = generate_embeddings(
                            chunks,
                            model
                        )

                        index = build_faiss_index(
                            embeddings
                        )

                        st.session_state.chunks = chunks

                        st.session_state.faiss_index = index

                        st.session_state.chat_history = []

                        st.success(
                            f"PDF processed successfully! "
                            f"{len(pages)} pages and "
                            f"{len(chunks)} chunks created."
                        )

        except Exception as error:

            st.error(
                f"PDF processing failed: {error}"
            )


# --------------------------------
# 13. Question and Answer
# --------------------------------

if st.session_state.faiss_index is not None:

    st.header("Step 2: Ask HR Questions")

    question = st.chat_input(
        "Ask something about HR policies..."
    )

    if question:

        if not api_key:

            st.error(
                "Please provide your Groq API key."
            )

        else:

            try:

                with st.spinner(
                    "Searching HR policy..."
                ):

                    model = load_embedding_model()

                    retrieved = retrieve_chunks(
                        question,
                        st.session_state.chunks,
                        st.session_state.faiss_index,
                        model
                    )

                    answer = generate_answer(
                        question,
                        retrieved,
                        api_key
                    )

                    st.session_state.chat_history.append({

                        "question": question,

                        "answer": answer,

                        "sources": retrieved

                    })

            except Exception as error:

                st.error(
                    f"Answer generation failed: {error}"
                )


# --------------------------------
# 14. Display Chat History
# --------------------------------

for chat in st.session_state.chat_history:

    with st.chat_message("user"):

        st.write(chat["question"])

    with st.chat_message("assistant"):

        st.write(chat["answer"])

        with st.expander(
            "View Retrieved HR Policy Sources"
        ):

            for source in chat["sources"]:

                st.markdown(
                    f"**PDF Page: {source['page']}**"
                )

                st.write(source["text"])

                st.divider()


# --------------------------------
# 15. Clear Chat
# --------------------------------

if st.session_state.chat_history:

    if st.button("Clear Chat History"):

        st.session_state.chat_history = []

        st.rerun()


# --------------------------------
# 16. Footer
# --------------------------------

st.divider()

st.caption(
    "HR Policy Assistant | "
    "Powered by RAG, FAISS, Sentence Transformers "
    "and Groq."
)

st.caption(
    "For important employment decisions, "
    "confirm policy interpretation with HR."
)
