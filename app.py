import os
import logging
import streamlit as st
from dotenv import load_dotenv

from unstructured.partition.auto import partition
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

# =========================
# Load env + logging
# =========================
load_dotenv()
logging.basicConfig(level=logging.INFO)

# =========================
# Streamlit page config
# =========================
st.set_page_config(page_title="AI Driven  Document Chatbot", layout="wide")

# =========================
# Prompt
# =========================
prompt = ChatPromptTemplate.from_template("""
You are a helpful AI assistant.
Answer the user's question using ONLY the context provided below.
If the answer is not found in the context, say:
"I could not find that information in the uploaded documents."

Context:
{context}

Question:
{question}

Answer:
""")

# =========================
# Groq LLM
# =========================
llm = ChatGroq(
    groq_api_key="API_KEY_HERE",
    model_name="llama-3.3-70b-versatile",
    temperature=0.3
)

# =========================
# Document loader
# =========================
def load_documents(file_paths):
    all_text = []

    for file_path in file_paths:
        try:
            elements = partition(filename=file_path)
            text_parts = []

            for element in elements:
                if hasattr(element, "text") and element.text:
                    text_parts.append(element.text)

            all_text.append("\n\n".join(text_parts))

        except Exception as e:
            logging.error(f"Error reading file {file_path}: {e}")

    return "\n\n".join(all_text)

# =========================
# Text splitter
# =========================
def split_text(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    return splitter.split_text(text)

# =========================
# Create vector store
# =========================
def create_vectorstore(chunks):
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )
    vectorstore = FAISS.from_texts(chunks, embedding=embeddings)
    return vectorstore

# =========================
# Format docs for prompt
# =========================
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

# =========================
# Build RAG chain
# =========================
def ask_question(vectorstore, question):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    chain = (
        {
            "context": retriever | format_docs,
            "question": RunnablePassthrough()
        }
        | prompt
        | llm
        | StrOutputParser()
    )

    return chain.invoke(question)

# =========================
# Save uploaded file
# =========================
def save_uploaded_file(uploaded_file):
    temp_dir = "temp"
    os.makedirs(temp_dir, exist_ok=True)

    file_path = os.path.join(temp_dir, uploaded_file.name)

    with open(file_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    return file_path

# =========================
# Main App
# =========================
def main():
    st.title("Multi Document AI Assistant")
    st.write("Upload PDF, DOCX, PPTX, or TXT files and ask questions about them.")

    # session state
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": "Hi! Upload documents and ask me anything about them."
            }
        ]

    if "vectorstore" not in st.session_state:
        st.session_state.vectorstore = None

    if "processed_files" not in st.session_state:
        st.session_state.processed_files = False

    # Sidebar uploader
    uploaded_files = st.sidebar.file_uploader(
        "Upload documents",
        type=["pdf", "docx", "pptx", "txt"],
        accept_multiple_files=True
    )

    # Process uploaded docs only once
    if uploaded_files and not st.session_state.processed_files:
        with st.spinner("Processing documents..."):
            file_paths = [save_uploaded_file(file) for file in uploaded_files]
            raw_text = load_documents(file_paths)

            if raw_text.strip():
                chunks = split_text(raw_text)
                st.session_state.vectorstore = create_vectorstore(chunks)
                st.session_state.processed_files = True
                st.sidebar.success("Documents processed successfully!")
            else:
                st.sidebar.error("No readable text found in uploaded files.")

    # Display chat history
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # User input
    user_question = st.chat_input("Ask a question about your documents...")

    if user_question:
        # show user msg
        st.session_state.messages.append({"role": "user", "content": user_question})
        with st.chat_message("user"):
            st.markdown(user_question)

        # assistant response
        with st.chat_message("assistant"):
            if st.session_state.vectorstore is None:
                answer = "Please upload and process documents first."
            else:
                with st.spinner("Thinking..."):
                    try:
                        answer = ask_question(st.session_state.vectorstore, user_question)
                    except Exception as e:
                        answer = f"Error: {str(e)}"

            st.markdown(answer)
            st.session_state.messages.append({"role": "assistant", "content": answer})


if __name__ == "__main__":
    main()
