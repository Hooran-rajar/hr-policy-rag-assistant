
# HR Policy Assistant

An AI-powered HR Policy Assistant built using
Retrieval-Augmented Generation (RAG).

Users can upload an HR policy PDF and ask questions
about its contents.

## Technologies

- Python
- Streamlit
- PyMuPDF
- Sentence Transformers
- FAISS
- Groq API
- openai/gpt-oss-20b

## RAG Workflow

1. Upload HR policy PDF.
2. Extract text using PyMuPDF.
3. Split text into chunks.
4. Generate embeddings using Sentence Transformers.
5. Store embeddings in FAISS.
6. Convert user questions into embeddings.
7. Retrieve relevant chunks.
8. Send retrieved context to Groq.
9. Generate an answer using the HR policy.

## Project Structure

hr-policy-rag-assistant/

- app.py
- requirements.txt
- README.md
- .gitignore

## Deployment

### Step 1: GitHub

1. Open https://github.com/
2. Create a new repository.
3. Name it hr-policy-rag-assistant.
4. Create the four files listed above.
5. Commit your changes.

### Step 2: Streamlit Cloud

1. Open https://share.streamlit.io/
2. Sign in using GitHub.
3. Select Create App.
4. Select your repository.
5. Select main branch.
6. Set the main file path to app.py.
7. Click Deploy.

### Step 3: Configure Groq API Key

1. Open https://console.groq.com/keys
2. Generate a Groq API key.
3. Open your deployed app settings.
4. Find Secrets.
5. Add:

GROQ_API_KEY = "your_actual_api_key"

6. Save and restart the application.

## Usage

1. Upload an HR policy PDF.
2. Click Process PDF.
3. Wait for the processing to finish.
4. Enter your HR question.
5. Read the AI-generated answer.
6. Check the retrieved passages and PDF pages.

## Limitations

- Supports text-based PDFs.
- Scanned PDFs require OCR.
- FAISS index is stored in application memory.
- Groq API is required for answer generation.
- Large PDFs may require additional memory.

## Security

Do not upload confidential employee records
without organizational approval.

Never publish your Groq API key on GitHub.

## License

Educational project.
