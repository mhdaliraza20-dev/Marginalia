import os
import tempfile
import uuid

import streamlit as st
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
st.set_page_config(page_title="Marginalia", page_icon="🔖", layout="wide")

STYLE = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Literata:opsz,wght@7..72,400;7..72,700&family=Atkinson+Hyperlegible:wght@400;700&display=swap');

.stApp, [data-testid="stHeader"], [data-testid="stBottom"] > div {
    background: #EEF3F1; color: #14302B;
}
.stApp p, .stApp li, .stApp label, .stApp button {
    font-family: 'Atkinson Hyperlegible', sans-serif;
}
.stApp h1, .stApp h2, .stApp h3 {
    font-family: 'Literata', serif; color: #14302B;
}
.block-container { max-width: 820px; padding-top: 4rem; }

/* Sidebar: the book's spine */
[data-testid="stSidebar"] { background: #14302B; border-right: 10px solid #F2C14E; }
[data-testid="stSidebar"] h2, [data-testid="stSidebar"] p,
[data-testid="stSidebar"] label, [data-testid="stSidebar"] small { color: #EEF3F1; }
[data-testid="stFileUploaderDropzone"] { background: #1F443D; border: 1px dashed #F2C14E; }
[data-testid="stFileUploaderDropzone"] span,
[data-testid="stFileUploaderFileName"] { color: #EEF3F1; }

.stButton button, [data-testid="stFileUploaderDropzone"] button {
    background: #FFFFFF; color: #14302B; border: 1px solid #14302B; border-radius: 4px;
}
.stButton button p { color: #14302B; }
.stButton button:hover { background: #F2C14E; color: #14302B; border-color: #14302B; }

[data-testid="stChatMessage"] { background: #FFFFFF; border-radius: 4px; padding: 1rem 1.2rem; }
[data-testid="stChatMessage"] p, [data-testid="stChatMessage"] li { color: #14302B; line-height: 1.65; }
[data-testid="stExpander"] { background: #FFF7DF; border-left: 4px solid #F2C14E; }
[data-testid="stExpander"] summary p, [data-testid="stExpander"] p { color: #14302B; }
[data-testid="stChatInput"] textarea { color: #14302B; }
[data-testid="stChatInput"] > div { background: #FFFFFF; }
</style>
"""
st.markdown(STYLE, unsafe_allow_html=True)

PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a helpful AI assistant.

Use ONLY the provided context to answer the question.

If the answer is not present in the context,
say: "I could not find the answer in the document."
"""),
    ("human", "Context:\n{context}\n\nQuestion:\n{question}"),
])

state = st.session_state
state.setdefault("store", None)
state.setdefault("messages", [])
state.setdefault("book", None)


def build_store(uploaded):
    """Turn an uploaded PDF into an in-memory vector store."""
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        tmp.write(uploaded.getvalue())
        path = tmp.name
    try:
        docs = PyPDFLoader(path).load()
    finally:
        os.remove(path)

    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    chunks = splitter.split_documents(docs)
    if not chunks:
        return None

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
    )
    # A unique collection per book, so answers never mix two PDFs
    return Chroma.from_documents(chunks, embeddings, collection_name=uuid.uuid4().hex)


def answer(question):
    retriever = state.store.as_retriever(
        search_type="mmr",
        search_kwargs={"k": 4, "fetch_k": 10, "lambda_mult": 0.5},
    )
    docs = retriever.invoke(question)
    context = "\n\n".join(d.page_content for d in docs)
    llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash")
    response = llm.invoke(PROMPT.invoke({"context": context, "question": question}))
    sources = [(d.metadata.get("page", 0) + 1, d.page_content) for d in docs]
    return response.text, sorted(sources)


def show_sources(sources):
    pages = ", ".join(str(p) for p in sorted({p for p, _ in sources}))
    with st.expander(f"Passages searched (PDF pages {pages})"):
        for page, text in sources:
            st.markdown(f"**Page {page}**")
            st.text(text[:400] + ("..." if len(text) > 400 else ""))


# ---------- Sidebar: choose a book ----------
with st.sidebar:
    st.header("🔖 Marginalia")
    uploaded = st.file_uploader("Your book (PDF)", type="pdf")

    if uploaded and st.button("Read this book", use_container_width=True):
        try:
            with st.spinner("Reading your book..."):
                store = build_store(uploaded)
            if store is None:
                st.error("No text found. This PDF may be scanned images.")
            else:
                state.store, state.book, state.messages = store, uploaded.name, []
        except Exception as e:
            st.error(f"Could not read the book: {e}")

    if state.book:
        st.write("Now reading:")
        st.text(state.book)
        if st.button("Clear chat", use_container_width=True):
            state.messages = []


# ---------- Main: conversation ----------
st.title("Ask your book anything" if state.store else "Open a book to begin")

question = None
if not state.store:
    st.write("Upload a PDF in the sidebar, then press **Read this book**.")
elif not state.messages:
    starters = [
        "What is this document about?",
        "List the key ideas.",
        "Which terms are defined?",
    ]
    for col, starter in zip(st.columns(3), starters):
        if col.button(starter, use_container_width=True):
            question = starter

for message in state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            show_sources(message["sources"])

typed = st.chat_input("Ask a question about the book", disabled=not state.store)
question = typed or question

if question and state.store:
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the pages..."):
                text, sources = answer(question)
        except Exception as e:
            st.error(f"Could not get an answer: {e}")
        else:
            st.markdown(text)
            show_sources(sources)
            state.messages += [
                {"role": "user", "content": question},
                {"role": "assistant", "content": text, "sources": sources},
            ]
