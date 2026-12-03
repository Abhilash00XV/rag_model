# rag_model
applications using RAG, LLM, streamlit

# RAG Document Q&A Chatbot

A simple RAG-based application that allows users to ask questions about research papers (PDFs). It uses HuggingFace embeddings, FAISS for vector storage, and Groq API for generating answers.

## Technologies Used
- Python
- Streamlit
- LangChain
- Groq API
- HuggingFace Embeddings
- FAISS
- PyPDF

## Project Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd RAG_Project
```

### 2. Install Dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure API Key

Create a `.env` file in the project directory and add:

```env
GROQ_API_KEY=your_groq_api_key
```

### 4. Add Research Papers

Create a folder named `research_papers` and place your PDF files inside it.

### 5. Run the Application

```bash
streamlit run app.py
```

## How to Use
1. Open the application in your browser.
2. Click **Embed Documents** to process the PDF files.
3. Enter a question related to the research papers.
4. Get answers generated using the Groq API.
5. View the retrieved document context and response time.

## Note
- HuggingFace embeddings are generated locally.
- A valid Groq API key is required.
- PDF files should be placed inside the `research_papers` folder.
