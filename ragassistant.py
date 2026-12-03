
import streamlit as st
import time
from io import BytesIO
from PyPDF2 import PdfReader

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate


st.set_page_config(
    page_title="RAG_ASSISTANT",
    page_icon="📚"
)


# Load embedding model only once
@st.cache_resource
def load_embeddings():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"batch_size": 4}
    )


# Initialize Ollama model
@st.cache_resource
def load_llm():

    return ChatOllama(
        model="gemma3:4b",
        temperature=0,
        num_predict=256,
        num_ctx=2048,
        num_thread=2,
        keep_alive="5m"
    )


# Process PDF
def process_pdf(pdf_bytes):

    pdf_reader = PdfReader(BytesIO(pdf_bytes))

    documents = []

    for page_number, page in enumerate(pdf_reader.pages):

        page_text = page.extract_text()

        if page_text and page_text.strip():

            documents.append(
                Document(
                    page_content=page_text,
                    metadata={"page": page_number + 1}
                )
            )

    if not documents:
        raise ValueError("Could not extract text from this PDF.")

    # Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100
    )

    chunks = text_splitter.split_documents(documents)

    # Generate embeddings
    embeddings = load_embeddings()

    # Create FAISS vector store
    vector_store = FAISS.from_documents(
        chunks,
        embeddings
    )

    return vector_store, len(chunks)


def main():

    st.title("📚 RAG_ASSISTANT")

    st.write(
        "Upload a PDF and ask questions using your local Gemma model."
    )

    # PDF Upload
    pdf = st.file_uploader(
        "Upload your PDF",
        type=["pdf"]
    )

    if pdf is not None:

        pdf_bytes = pdf.getvalue()

        if st.session_state.get("pdf_hash") != hash(pdf_bytes):

            with st.spinner("Processing PDF..."):

                try:

                    vector_store, chunk_count = process_pdf(pdf_bytes)

                    st.session_state.pdf_hash = hash(pdf_bytes)
                    st.session_state.vector_store = vector_store
                    st.session_state.chunk_count = chunk_count
                    st.session_state.messages = []

                except Exception as e:

                    st.error(f"PDF processing error: {e}")
                    return

        st.success("PDF uploaded successfully!")

        st.write(
            f"📄 Total text chunks: {st.session_state.chunk_count}"
        )

        # Initialize chat history
        if "messages" not in st.session_state:
            st.session_state.messages = []

        # Display chat history
        for message in st.session_state.messages:

            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # User question
        query = st.chat_input("Ask a question about your PDF...")

        if query:

            st.session_state.messages.append({
                "role": "user",
                "content": query
            })

            with st.chat_message("user"):
                st.markdown(query)

            with st.chat_message("assistant"):

                with st.spinner("Gemma is generating an answer..."):

                    try:

                        # Retrieve relevant chunks
                        docs = st.session_state.vector_store.similarity_search(
                            query,
                            k=3
                        )

                        # Prepare context
                        context = "\n\n".join(
                            [
                                f"Page {doc.metadata['page']}:\n{doc.page_content}"
                                for doc in docs
                            ]
                        )

                        # Load local Ollama model
                        llm = load_llm()

                        # Create prompt
                        prompt = ChatPromptTemplate.from_messages([
                            (
                                "system",
                                """You are a PDF question-answering assistant.

Answer the question using ONLY the provided PDF context.

If the answer is not present in the context,
say: "The answer is not available in the PDF."

Do not make up information.

PDF Context:
{context}
"""
                            ),
                            ("human", "{question}")
                        ])

                        # Create RAG chain
                        chain = prompt | llm

                        # Start timer
                        start_time = time.perf_counter()

                        # Generate answer
                        response = chain.invoke({
                            "context": context,
                            "question": query
                        })

                        # End timer
                        end_time = time.perf_counter()

                        # Calculate time taken
                        response_time = end_time - start_time

                        answer = response.content

                        st.markdown(answer)

                        # Display response generation time
                        st.caption(
                            f"⏱️ Response generated in {response_time:.2f} seconds"
                        )

                        # Display source pages
                        pages = sorted(set(
                            doc.metadata["page"] for doc in docs
                        ))

                        st.caption(
                            "Source pages: " +
                            ", ".join(map(str, pages))
                        )

                        # Save assistant response
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": answer
                        })

                    except Exception as e:

                        st.error(f"Error generating answer: {e}")


if __name__ == "__main__":
    main()
