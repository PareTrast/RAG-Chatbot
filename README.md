# Document-Grounded RAG Chatbot with Gemini & FAISS

This project is a simple yet powerful Retrieval-Augmented Generation (RAG) chatbot built with Python. It uses Google's Gemini models for language understanding and generation, FAISS for efficient vector search, and Streamlit for the user interface.

The chatbot answers questions based *only* on the content of `.txt` documents you provide, ensuring that its responses are grounded in a specific knowledge base.

## Features

- **Document-Grounded Responses**: Answers are generated strictly from the information found in the provided text files. All text files should be placed into the `data` folder. Current test data includes two .txt files: 30-days-of-react-ebook-fullstackio and flask_tutorial. Add more files that you need to customize.