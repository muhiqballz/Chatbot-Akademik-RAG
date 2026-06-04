import streamlit as st
import os
import json
import shutil
from datetime import datetime
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

# --- 1. Konfigurasi Halaman Tampilan Web ---
st.set_page_config(
    page_title="Chatbot Akademik RAG",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- 2. Custom CSS untuk Styling Modern (Dark Mode Compatible) ---
st.markdown("""
<style>
    /* Light Mode */
    @media (prefers-color-scheme: light) {
        .main, [data-testid="stAppViewContainer"] { background-color: #ffffff; }
        [data-testid="stSidebar"] { background-color: #ffffff; border-right: 1px solid #e5e7eb; }
        [data-testid="stSidebar"] * { color: #1f2937; }
        .stChatInputContainer { background-color: #ffffff; border-top: 1px solid #d1d5db; }
        .streamlit-expanderHeader { background-color: #f5f5f5; }
        .stButton button { color: #1f2937; }
        .stMarkdownContainer * { color: #1f2937; }
    }
    
    /* Dark Mode */
    @media (prefers-color-scheme: dark) {
        .main, [data-testid="stAppViewContainer"] { background-color: #0d1117; }
        [data-testid="stSidebar"] { background-color: #1a1f2e; border-right: 1px solid #30363d; }
        [data-testid="stSidebar"] * { color: #e0e6ed !important; }
        .stChatInputContainer { background-color: #0d1117; border-top: 1px solid #30363d; }
        .streamlit-expanderHeader { background-color: #21262d; }
        .stButton button { background-color: #21262d; color: #e0e6ed; }
        .stButton button:hover { background-color: #10a37f; color: white; }
        .stMarkdownContainer * { color: #e0e6ed !important; }
    }
    
    /* Universal Styling */
    [data-testid="stAppViewContainer"] { padding-top: 2rem; }
    
    .stButton button {
        border-radius: 8px;
        font-weight: 600;
        transition: all 0.2s;
    }
    
    .stButton button:hover {
        background-color: #10a37f;
        color: white;
    }
    
    .stDivider { margin: 1rem 0; }
    
    .streamlit-expanderHeader {
        border-radius: 8px;
        padding: 12px;
        cursor: pointer;
    }
    
    .stAlert { border-radius: 8px; }
    
    /* Chat Container */
    .chat-container {
        display: flex;
        flex-direction: column;
        gap: 1rem;
        max-width: 900px;
        margin: 0 auto;
    }
    
    /* User & Assistant Messages */
    .user-message { display: flex; justify-content: flex-end; margin-bottom: 1rem; }
    .user-message-content {
        background-color: #10a37f;
        color: white;
        padding: 12px 16px;
        border-radius: 18px;
        max-width: 70%;
        word-wrap: break-word;
        box-shadow: 0 1px 2px rgba(0, 0, 0, 0.1);
    }
    
    .assistant-message { display: flex; justify-content: flex-start; margin-bottom: 1rem; }
    
    @media (prefers-color-scheme: light) {
        .assistant-message-content {
            background-color: #f7f7f7;
            color: #333;
            padding: 12px 16px;
            border-radius: 18px;
            max-width: 70%;
            word-wrap: break-word;
            box-shadow: 0 1px 2px rgba(0, 0, 0, 0.05);
        }
    }
    
    @media (prefers-color-scheme: dark) {
        .assistant-message-content {
            background-color: #21262d;
            color: #e0e6ed;
            padding: 12px 16px;
            border-radius: 18px;
            max-width: 70%;
            word-wrap: break-word;
            box-shadow: 0 1px 2px rgba(0, 0, 0, 0.3);
        }
    }
</style>
""", unsafe_allow_html=True)

# --- 2. Load Model & Database (Di-cache agar web tidak lambat saat di-refresh) ---
@st.cache_resource
def load_knowledge_base():
    load_dotenv()
    if not os.getenv("GEMINI_API_KEY"):
        st.error("❌ GEMINI_API_KEY tidak ditemukan di .env!")
        st.stop()

    if not os.path.exists("vectorstore/faiss_index"):
        st.error("❌ Vectorstore belum ada! Jalankan dulu di terminal: `python ingest_data.py`")
        st.stop()

    # Load Embeddings & FAISS
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")
    vectorstore = FAISS.load_local("vectorstore/faiss_index", embeddings, allow_dangerous_deserialization=True)
    
    # MENGGUNAKAN MMR: Mengambil sampel topik yang bervariasi agar dokumen jadwal tidak tertutup dokumen besar
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 10})

    # Load LLM Google Gemini
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

    # --- KONTEKS CONVERSATION MEMORY ---
    # Prompt untuk merumuskan ulang pertanyaan berdasarkan chat history agar pencarian dokumen (.txt) akurat
    contextualize_q_system_prompt = (
        "Mengingat riwayat obrolan dan pertanyaan terbaru pengguna "
        "yang mungkin merujuk pada konteks dalam riwayat obrolan tersebut, "
        "formulasikan pertanyaan yang mandiri (standalone question) yang dapat dipahami "
        "tanpa melihat riwayat obrolan. JANGAN menjawab pertanyaan tersebut, "
        "cukup formulasikan ulang jika perlu, jika tidak biarkan seperti aslinya."
    )
    contextualize_q_prompt = ChatPromptTemplate.from_messages([
        ("system", contextualize_q_system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    
    # Membuat retriever yang peka terhadap riwayat obrolan
    history_aware_retriever = create_history_aware_retriever(
        llm, retriever, contextualize_q_prompt
    )

    # Prompt Sistem Ketat Anti-Halusinasi
    system_prompt = (
        "Kamu adalah asisten akademik kampus yang sangat cerdas dan ramah. "
        "Gunakan HANYA potongan konteks dokumen berikut untuk menjawab pertanyaan mahasiswa. "
        "Jika jawabannya tidak ada di dalam konteks, katakan dengan jujur: "
        "'Maaf, saya tidak menemukan informasi tersebut di dalam buku pedoman kampus.' "
        "Jangan pernah mengarang jawaban dari luar dokumen.\n\n"
        "Konieks Dokumen:\n{context}"
    )

    qa_prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])

    question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
    
    # Gabungkan menjadi RAG Chain utuh yang mendukung memori dan dokumen .txt
    rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)
    return rag_chain

# Panggil fungsi load database dan model
rag_chain = load_knowledge_base()

# --- 3. Fungsi untuk Menyimpan & Load Chat History ---
CHAT_HISTORY_DIR = "chat_history"
os.makedirs(CHAT_HISTORY_DIR, exist_ok=True)

def get_chat_id():
    """Generate or get current chat ID"""
    if "chat_id" not in st.session_state:
        st.session_state.chat_id = None
    return st.session_state.chat_id

def save_chat(chat_id, messages):
    """Simpan chat ke file JSON"""
    if not messages or not chat_id:
        return
    file_path = os.path.join(CHAT_HISTORY_DIR, f"{chat_id}.json")
    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(messages, f, ensure_ascii=False, indent=2)

def load_chat(chat_id):
    """Load chat dari file JSON"""
    file_path = os.path.join(CHAT_HISTORY_DIR, f"{chat_id}.json")
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def get_all_chats():
    """Dapatkan daftar semua chat yang disimpan"""
    if not os.path.exists(CHAT_HISTORY_DIR):
        return []
    chats = []
    for filename in sorted(os.listdir(CHAT_HISTORY_DIR), reverse=True):
        if filename.endswith(".json"):
            chat_id = filename[:-5]
            file_path = os.path.join(CHAT_HISTORY_DIR, filename)
            try:
                with open(file_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                if data:
                    preview = data[0]["content"][:50] if data else "Chat Kosong"
                    timestamp = datetime.fromtimestamp(os.path.getmtime(file_path))
                    chats.append({
                        "id": chat_id,
                        "preview": preview,
                        "timestamp": timestamp.strftime("%d/%m/%Y %H:%M"),
                        "count": len(data)
                    })
            except:
                pass
    return chats

def delete_chat(chat_id):
    """Hapus chat dari file"""
    file_path = os.path.join(CHAT_HISTORY_DIR, f"{chat_id}.json")
    if os.path.exists(file_path):
        os.remove(file_path)

# --- 4. Memori Obrolan (Session State) ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "chat_id" not in st.session_state:
    st.session_state.chat_id = None

# --- 5. SIDEBAR: Menu & Settings ---
with st.sidebar:
    st.markdown("## 📚 Chatbot Akademik")
    st.markdown("---")
    
    # Tombol New Chat
    col1, col2 = st.columns(2)
    with col1:
        if st.button("➕ Chat Baru", use_container_width=True):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            st.session_state.chat_id = timestamp
            st.session_state.messages = []
            st.rerun()
    
    with col2:
        if st.button("🗑️ Hapus", use_container_width=True):
            if st.session_state.chat_id:
                delete_chat(st.session_state.chat_id)
            st.session_state.messages = []
            st.session_state.chat_id = None
            st.success("Chat dihapus!")
            st.rerun()
    
    st.markdown("---")
    
    # Info tentang Chat
    st.markdown("### 📖 Tentang")
    st.info(
        "🤖 Asisten akademik kampus yang cerdas dan ramah.\n\n"
        "Tanyakan tentang:\n"
        "- 📋 Pedoman akademik\n"
        "- 📅 Jadwal kelas\n"
        "- 🏢 Panduan magang\n"
        "- 👨‍🏫 Informasi dosen\n"
        "- 📝 Panduan Tugas Akhir"
    )
    
    st.markdown("---")
    
    # Riwayat Chat Lama
    st.markdown("### 📜 Riwayat Chat")
    all_chats = get_all_chats()
    
    if all_chats:
        for chat in all_chats:
            col1, col2 = st.columns([5, 1])
            with col1:
                if st.button(
                    f"📝 {chat['preview']}...\n_{chat['timestamp']}_",
                    key=f"load_{chat['id']}",
                    use_container_width=True
                ):
                    st.session_state.chat_id = chat['id']
                    st.session_state.messages = load_chat(chat['id'])
                    st.rerun()
            with col2:
                if st.button("🗑️", key=f"del_{chat['id']}"):
                    delete_chat(chat['id'])
                    st.rerun()
    else:
        st.caption("💭 Belum ada riwayat chat")
    
    st.markdown("---")
    st.caption("Chat otomatis tersimpan & dapat dimuat kembali")

# --- 5. MAIN AREA: Chat Display & Input ---
st.markdown("### 🤖 Chatbot Akademik Fasilkom")
st.markdown("Tanyakan apa saja seputar pedoman akademik, jadwal kelas, panduan magang, atau informasi dosen")
st.divider()

# Container untuk chat messages
chat_container = st.container()

with chat_container:
    if not st.session_state.messages:
        st.markdown("""
        <div style='text-align: center; padding: 2rem; color: #999;'>
            <h3>👋 Selamat Datang!</h3>
            <p>Mulai percakapan dengan bertanya tentang hal-hal akademis.</p>
        </div>
        """, unsafe_allow_html=True)
    else:
        # Tampilkan riwayat obrolan
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                with st.chat_message("user", avatar="👤"):
                    st.markdown(msg["content"])
            else:
                with st.chat_message("assistant", avatar="🤖"):
                    st.markdown(msg["content"])
                    if "sources" in msg and msg["sources"]:
                        with st.expander("📚 Lihat Sumber Sitasi"):
                            for source in msg["sources"]:
                                st.markdown(source)

# Input pertanyaan di bawah
st.divider()
if pertanyaan := st.chat_input("💬 Ketik pertanyaan Anda..."):
    # Generate chat_id jika belum ada
    if not st.session_state.chat_id:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        st.session_state.chat_id = timestamp
    
    # Tampilkan pertanyaan pengguna
    st.session_state.messages.append({"role": "user", "content": pertanyaan})
    
    # Simpan chat ke file
    save_chat(st.session_state.chat_id, st.session_state.messages)
    
    # Tampilkan ulang chat dengan pertanyaan baru
    chat_container.empty()
    with chat_container:
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                with st.chat_message("user", avatar="👤"):
                    st.markdown(msg["content"])
            else:
                with st.chat_message("assistant", avatar="🤖"):
                    st.markdown(msg["content"])
                    if "sources" in msg and msg["sources"]:
                        with st.expander("📚 Lihat Sumber Sitasi"):
                            for source in msg["sources"]:
                                st.markdown(source)

    # Mempersiapkan format Chat History untuk LangChain
    chat_history = []
    for msg in st.session_state.messages[:-1]:
        if msg["role"] == "user":
            chat_history.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            chat_history.append(AIMessage(content=msg["content"]))

    # Proses respon dari AI
    with chat_container:
        with st.chat_message("assistant", avatar="🤖"):
            with st.spinner("⏳ Mencari informasi..."):
                try:
                    response = rag_chain.invoke({"input": pertanyaan, "chat_history": chat_history})
                    jawaban_ai = response["answer"]
                    
                    # Tampilkan jawaban
                    st.markdown(jawaban_ai)

                    # Ekstrak sitasi
                    daftar_sitasi = []
                    if "context" in response and response["context"]:
                        file_tercetak = set()
                        for doc in response["context"]:
                            nama_file = os.path.basename(doc.metadata.get('source', 'Dokumen Akademik'))
                            kutipan = doc.page_content[:120].replace('\n', ' ')
                            teks_sitasi = f"- **Sumber: {nama_file}**\n> *\"{kutipan}...\"*"
                            
                            key_check = f"{nama_file}-{kutipan[:30]}"
                            if key_check not in file_tercetak:
                                daftar_sitasi.append(teks_sitasi)
                                file_tercetak.add(key_check)
                        
                        if daftar_sitasi:
                            with st.expander("📚 Lihat Sumber Sitasi"):
                                for source in daftar_sitasi:
                                    st.markdown(source)

                    # Simpan ke session
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": jawaban_ai,
                        "sources": daftar_sitasi
                    })
                    
                    # Simpan chat ke file
                    save_chat(st.session_state.chat_id, st.session_state.messages)

                except Exception as e:
                    st.error(f"❌ Terjadi kesalahan: {e}")