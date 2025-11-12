import streamlit as st
import os
import glob
import numpy as np
import pickle
import faiss
from google import genai
from google.genai.errors import APIError
from dotenv import load_dotenv

# Load environment variables (for local testing only)
load_dotenv()

# --- Configuration ---
# NOTE: GEMINI_API_KEY must be set in your environment or Streamlit Secrets
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = "gemini-2.5-flash"
EMBEDDING_MODEL = "models/embedding-001"
FAISS_INDEX_PATH = "faiss_index.pkl"
DATA_DIR = "./data"

# --- Initialization and Caching ---


@st.cache_resource
def get_gemini_client():
    """Initializes the Gemini Client, returns None if API Key is missing."""
    if not GEMINI_API_KEY:
        return None
    try:
        return genai.Client(api_key=GEMINI_API_KEY)
    except Exception as e:
        st.error(f"Failed to initialize Gemini Client: {e}")
        return None


def load_documents_and_split():
    """Loads all text files and splits them into chunks."""
    documents = []

    if not os.path.exists(DATA_DIR):
        st.error("The 'data/' directory is missing. Please add .txt files.")
        return None

    # Load TXT files ONLY
    for file_path in glob.glob(os.path.join(DATA_DIR, "*.txt")):
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                documents.append(f.read())
        except Exception as e:
            st.warning(f"Could not load text file {file_path}: {e}")

    if not documents:
        st.error("No text documents found in the 'data/' directory (.txt).")
        return None

    # Simple chunking logic (split by double newline)
    final_chunks = []
    chunk_size = 1000
    for doc in documents:
        chunks = [chunk.strip() for chunk in doc.split("\n\n") if chunk.strip()]
        for chunk in chunks:
            if len(chunk) > chunk_size:
                for i in range(0, len(chunk), chunk_size):
                    final_chunks.append(chunk[i : i + chunk_size].strip())
            else:
                final_chunks.append(chunk)

    return final_chunks


# CRITICAL FIXES: 1. Argument name is _client. 2. Uses correct positional arguments. 3. Unpacks embedding objects.
@st.cache_resource
def index_documents(_client):
    """Creates embeddings for chunks and builds the FAISS index."""
    st.warning("Indexing documents... This happens only once or when code changes.")

    chunks = load_documents_and_split()
    if not chunks:
        return None, None

    batch_size = 50
    all_embeddings = []

    try:
        for i in range(0, len(chunks), batch_size):
            batch = chunks[i : i + batch_size]

            response = _client.models.embed_content(
                model=EMBEDDING_MODEL,  # Pass model name as a keyword argument
                contents=batch,  # Pass content as a keyword argument
            )

            # FIX: Iterate through each embedding object and grab its 'values'
            for embedding_object in response.embeddings:
                all_embeddings.extend(embedding_object.values)

    except APIError as e:
        st.error(f"Gemini Embedding API Error: {e}")
        return None, None

    embeddings_array = np.array(all_embeddings, dtype="float32")

    if embeddings_array.size == 0:
        st.error("No embedding data returned.")
        return None, None

    dimension = embeddings_array.size // len(chunks)
    embeddings_array = embeddings_array.reshape(len(chunks), dimension)

    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings_array)

    with open(FAISS_INDEX_PATH, "wb") as f:
        pickle.dump((index, chunks), f)

    st.success(f"Successfully indexed {len(chunks)} chunks using FAISS.")
    return index, chunks


@st.cache_resource
def load_index():
    """Loads the pre-built FAISS index and chunks."""
    if os.path.exists(FAISS_INDEX_PATH):
        try:
            with open(FAISS_INDEX_PATH, "rb") as f:
                return pickle.load(f)
        except Exception as e:
            st.error(f"Error loading FAISS index: {e}")
            return None, None
    return None, None


def retrieve_and_generate(client, question, index, chunks):
    """Retrieves relevant context and uses the LLM to generate the answer."""
    try:
        # 1. Embed the query
        query_embedding_response = client.models.embed_content(
            model=EMBEDDING_MODEL, contents=[question]
        )

        # FIX: Access the first embedding object, and grab its values
        query_embedding = np.array(
            query_embedding_response.embeddings[0].values,  # Access the raw float list
            dtype="float32",
        ).reshape(1, -1)

        # 2. Search FAISS index
        k = 3
        D, I = index.search(query_embedding, k)

        # 3. Compile context
        context = "\n\n---\n\n".join([chunks[i] for i in I[0]])

        # 4. Create the grounding prompt (unchanged)
        PROMPT_TEMPLATE = f"""
        You are a helpful assistant. Use the following pieces of context to answer the question at the end. 
        **You must only use information found in the context.** If the context does not contain the answer, state that you cannot answer based on the provided documents.

        CONTEXT:
        ---
        {context}
        ---

        QUESTION: {question}
        """

        # 5. Generate response using Gemini (already correct)
        response = client.models.generate_content(
            model=MODEL_NAME, contents=[PROMPT_TEMPLATE]
        )
        return response.text
    except APIError as e:
        return f"API Error during generation: {e}. Please check your API key and permissions."
    except Exception as e:
        return f"An unexpected error occurred: {e}"


# --- Streamlit UI ---


def main():
    st.set_page_config(page_title="Document Grounded Chatbot (RAG)", layout="centered")
    st.title("🤖 Pure Python RAG Q&A Chatbot (TXT Only)")
    st.subheader("Answers are grounded strictly on provided .txt documents.")

    client = get_gemini_client()

    # CRITICAL API KEY CHECK: If client is None, display error and stop.
    if client is None:
        st.error(
            "Cannot initialize RAG. Please ensure GEMINI_API_KEY is set correctly."
        )
        st.stop()

    # Check/load/index documents. This MUST return a tuple or None, None
    index, chunks = load_index()
    if index is None or chunks is None:
        # Pass the client object here
        index, chunks = index_documents(client)
        if index is None:  # Indexing failed or client failed within indexing
            st.error("Indexing failed. Cannot proceed with RAG.")
            st.stop()

    # Initialize chat history
    if "messages" not in st.session_state:
        st.session_state.messages = []
        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": "Hello! I am grounded on the documents provided. Ask me a question!",
            }
        )

    # Display chat messages from history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Accept user input
    if prompt := st.chat_input("Ask a question about the documents..."):
        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.spinner("Searching documents and generating response..."):
            response = retrieve_and_generate(client, prompt, index, chunks)

            with st.chat_message("assistant"):
                st.markdown(response)
            st.session_state.messages.append({"role": "assistant", "content": response})


if __name__ == "__main__":
    main()
