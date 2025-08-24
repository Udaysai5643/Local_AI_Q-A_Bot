import os
import time
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain.chains import RetrievalQA
from langchain.memory import ConversationBufferMemory

# -------------------------
# CONFIG
# -------------------------
BASE_DB_DIR = "chroma_dbs"
UPLOAD_DIR = "uploaded_docs"
os.makedirs(BASE_DB_DIR, exist_ok=True)
os.makedirs(UPLOAD_DIR, exist_ok=True)

st.set_page_config(page_title="📄 Local AI Q&A Bot", layout="wide")

# -------------------------
# HEADER
# -------------------------
st.markdown(
    """
    <div style="text-align:center; margin-bottom:20px;">
        <h1>📄 Local AI Q&A Bot</h1>
        <p>Chat with AI!</p>
    </div>
    """, unsafe_allow_html=True
)

# -------------------------
# SIDEBAR
# -------------------------
with st.sidebar:
    st.markdown(
        """
        <div style="text-align:center; padding:10px; border-bottom:1px solid #444;">
            <h2 style="margin-bottom:5px;">🤖 Local AI Bot</h2>
            <p style="font-size:14px; color:gray;">Chat with your documents</p>
        </div>
        """,
        unsafe_allow_html=True
    )

    with st.expander("📂 Upload Document", expanded=True):
        uploaded_file = st.file_uploader("Choose a document (PDF, TXT, or MD)", type=["pdf", "txt", "md"])

    st.markdown("---")

    with st.expander("⚙️ LLM Settings", expanded=True):
        llm_model = st.selectbox("Choose LLM", ["mistral", "llama2"])
        num_ctx = st.slider("Context size", 128, 2048, 512, step=128)
        max_tokens = st.slider("Max tokens per response", 64, 1024, 256, step=64)
        k_value = st.slider("Number of chunks to retrieve (k)", 1, 5, 2)

    st.markdown("---")

    if st.button("🗑️ Clear Chat"):
        st.session_state.chat_history = []
        st.success("✅ Chat cleared!")

# -------------------------
# MAIN AREA
# -------------------------
if uploaded_file:
    # Save file
    file_path = os.path.join(UPLOAD_DIR, uploaded_file.name)
    with open(file_path, "wb") as f:
        f.write(uploaded_file.read())
    st.success(f"✅ File uploaded: {uploaded_file.name}")

    # DB path
    file_db = os.path.splitext(uploaded_file.name)[0] + "_db"
    db_path = os.path.join(BASE_DB_DIR, file_db)
    st.session_state.db_path = db_path

    # Load docs + embeddings
    start_time = time.perf_counter()
    if not os.path.exists(db_path):
        with st.spinner("🔄 Creating new vector DB..."):
            loader = PyPDFLoader(file_path) if file_path.endswith(".pdf") else TextLoader(file_path, encoding="utf-8")
            docs = loader.load()
            splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
            split_docs = splitter.split_documents(docs)
            st.info(f"📄 Number of chunks: {len(split_docs)}")

            embeddings = OllamaEmbeddings(model="nomic-embed-text")
            vectordb = Chroma.from_documents(split_docs, embedding=embeddings, persist_directory=db_path)
            st.success("✅ Embeddings created and cached!")
    else:
        with st.spinner("⚡ Loading cached embeddings..."):
            embeddings = OllamaEmbeddings(model="nomic-embed-text")
            vectordb = Chroma(persist_directory=db_path, embedding_function=embeddings)
            st.success("✅ Cached embeddings loaded!")

    st.info(f"⏱️ DB load & ingestion latency: {time.perf_counter() - start_time:.2f}s")

    # ✅ Show DB size here (after it’s created/loaded)
    if os.path.exists(db_path):
        db_size = sum(
            os.path.getsize(os.path.join(db_path, f))
            for f in os.listdir(db_path)
            if os.path.isfile(os.path.join(db_path, f))
        )
        st.sidebar.info(f"💾 Vector DB size: {db_size / 1024:.2f} KB")

    # Setup retriever + LLM
    retriever = vectordb.as_retriever(search_kwargs={"k": k_value})
    llm = OllamaLLM(model=llm_model, options={"num_ctx": num_ctx, "max_tokens": max_tokens})
    memory = ConversationBufferMemory(memory_key="chat_history", return_messages=True)
    qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever, return_source_documents=True)

    # -------------------------
    # Chat
    # -------------------------
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if "input_text" not in st.session_state:
        st.session_state.input_text = ""

    def submit():
        query = st.session_state.input_text
        if query:
            with st.spinner("🤔 Thinking..."):
                start = time.perf_counter()
                result = qa.invoke(query)
                latency = time.perf_counter() - start
                answer = result["result"]
                sources = result.get("source_documents", [])
                st.session_state.chat_history.append({
                    "question": query,
                    "answer": answer,
                    "sources": sources,
                    "latency": latency
                })
            st.session_state.input_text = ""  # clear

    # Chat Display
    chat_container = st.empty()
    with chat_container.container():
        for chat in st.session_state.chat_history:
            st.markdown(
                f"""
                <div style="display:flex; justify-content:flex-end; margin:8px 0;">
                    <div style="background-color:#4B8BBE; color:white; padding:10px 15px; border-radius:15px 0px 15px 15px; max-width:70%; word-wrap:break-word;">
                        {chat['question']}
                    </div>
                </div>
                """, unsafe_allow_html=True
            )
            st.markdown(
                f"""
                <div style="display:flex; justify-content:flex-start; margin:8px 0;">
                    <div style="background-color:#2B2B2B; color:white; padding:10px 15px; border-radius:0px 15px 15px 15px; max-width:70%; word-wrap:break-word;">
                        {chat['answer']}<br>
                        <span style="font-size:12px; color:#AAAAAA;">⏱ {chat.get('latency', 0):.2f}s</span>
                    </div>
                </div>
                """, unsafe_allow_html=True
            )
            if chat["sources"]:
                with st.expander("📚 Sources"):
                    for doc in chat["sources"]:
                        st.write(doc.page_content[:1000] + ("..." if len(doc.page_content) > 1000 else ""))

        # Auto-scroll
        st.markdown(
            """
            <script>
            const chat = window.parent.document.querySelector('.main .block-container');
            if (chat) { chat.scrollTo({ top: chat.scrollHeight, behavior: 'smooth' }); }
            </script>
            """,
            unsafe_allow_html=True
        )

    st.text_input("💬 Type your question here:", key="input_text", on_change=submit)
