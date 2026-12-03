
import streamlit as st
import os
import time

from dotenv import load_dotenv

# Groq LLM
from langchain_groq import ChatGroq

# HuggingFace Embeddings (Local)
from langchain_huggingface import HuggingFaceEmbeddings

from langchain_text_splitters import RecursiveCharacterTextSplitter

from langchain_classic.chains.combine_documents import (
    create_stuff_documents_chain
)

from langchain_core.prompts import ChatPromptTemplate

from langchain_classic.chains import create_retrieval_chain

from langchain_community.vectorstores import FAISS
from langchain_community.document_loaders import PyPDFDirectoryLoader


# --------------------------------------------------
# 1. Load Environment Variables
# --------------------------------------------------

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    st.error("GROQ_API_KEY not found. Check your .env file.")
    st.stop()


# --------------------------------------------------
# 2. Initialize Groq LLM
# --------------------------------------------------

llm = ChatGroq(
    model="qwen/qwen3.8-27b",
    api_key=GROQ_API_KEY,
    temperature=0
)


# --------------------------------------------------
# 3. Define Prompt Template
# --------------------------------------------------

prompt = ChatPromptTemplate.from_template(
    """
    Answer the questions based on the provided context only.

    If the answer is not available in the context,
    clearly mention that you don't know.

    Provide accurate and relevant answers.

    <context>
    {context}
    </context>

    Question: {input}

    Answer:
    """
)


# --------------------------------------------------
# 4. Initialize HuggingFace Embeddings
# --------------------------------------------------

@st.cache_resource
def load_embedding_model():

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    return embeddings


# --------------------------------------------------
# 5. Create Vector Embeddings
# --------------------------------------------------

def create_vector_embedding():

    try:

        # Load PDF Documents
        loader = PyPDFDirectoryLoader("research_papers")

        docs = loader.load()

        st.write("Loaded Documents:", len(docs))

        if not docs:
            st.error(
                "No PDF documents found. "
                "Check your research_papers folder."
            )
            return False

        # Split Documents into Chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        final_docs = text_splitter.split_documents(docs)

        st.write("Total Text Chunks:", len(final_docs))

        if not final_docs:
            st.error("No text chunks generated.")
            return False

        # Load Local Embedding Model
        with st.spinner("Loading HuggingFace embedding model..."):

            embeddings = load_embedding_model()

        # Create FAISS Vector Database
        with st.spinner("Creating FAISS vector database..."):

            vectordb = FAISS.from_documents(
                final_docs,
                embeddings
            )

        # Store in Streamlit Session State
        st.session_state.vectordb = vectordb
        st.session_state.final_docs = final_docs

        return True

    except Exception as e:

        st.error(f"Error creating vector database: {e}")

        return False


# --------------------------------------------------
# 6. Streamlit User Interface
# --------------------------------------------------

st.title("RAG Document Q&A Chatbot")

st.write(
    "Upload your research papers into the research_papers "
    "folder and ask questions based on their content."
)

st.caption(
    "LLM: Groq Qwen 3.8 27B | "
    "Embeddings: HuggingFace | Vector Database: FAISS"
)


# --------------------------------------------------
# 7. Embed Documents Button
# --------------------------------------------------

if st.button("Embed Documents"):

    with st.spinner("Processing PDFs and creating embeddings..."):

        success = create_vector_embedding()

        if success:
            st.success("Vector Database created successfully!")


# --------------------------------------------------
# 8. User Query
# --------------------------------------------------

user_query = st.text_input(
    "Enter your question about the research papers:"
)


# --------------------------------------------------
# 9. Retrieve and Generate Answer
# --------------------------------------------------

if user_query:

    if "vectordb" not in st.session_state:

        st.warning("Please click 'Embed Documents' first.")

    else:

        try:

            # Create Document Chain
            document_chain = create_stuff_documents_chain(
                llm,
                prompt
            )

            # Create Retriever
            retriever = st.session_state.vectordb.as_retriever(
                search_kwargs={"k": 3}
            )

            # Create Retrieval Chain
            retrieval_chain = create_retrieval_chain(
                retriever,
                document_chain
            )

            # Generate Answer
            with st.spinner(
                "Searching documents and generating answer..."
            ):

                start = time.perf_counter()

                answer = retrieval_chain.invoke(
                    {"input": user_query}
                )

                end = time.perf_counter()

            # Display Answer
            st.subheader("Answer")

            st.write(answer["answer"])

            st.caption(
                f"Response Time: {end - start:.2f} seconds"
            )

            # Display Retrieved Context
            with st.expander("View RAG Context"):

                for i, doc in enumerate(answer["context"]):

                    st.write(f"Document {i + 1}")

                    st.write(doc.page_content)

                    st.write(
                        "Source:",
                        doc.metadata.get("source", "Unknown")
                    )

                    st.write(
                        "Page:",
                        doc.metadata.get("page", "Unknown")
                    )

                    st.write("---")

        except Exception as e:

            st.error(f"Error generating answer: {e}")
