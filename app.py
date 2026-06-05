import streamlit as st
import os
import json
import random
from datetime import datetime
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

# ─────────────────────────────────────────────
# 1. PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Chatbot Akademik Fasilkom",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# 2. GLOBAL CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:ital,wght@0,300;0,400;0,500;0,600;0,700;0,800&display=swap');

/* ── RESET & BASE ── */
*, *::before, *::after { box-sizing: border-box; }
html, body, [data-testid="stAppViewContainer"], .main {
    font-family: 'Plus Jakarta Sans', sans-serif !important;
    background: #0b0919 !important;
    color: #e2d9f3 !important;
}
[data-testid="stAppViewContainer"] > .main { padding-top: 0 !important; }
[data-testid="stMain"] > .block-container { padding: 1.5rem 2.5rem 2rem !important; max-width: 860px; }

/* ── SIDEBAR ── */
[data-testid="stSidebar"] {
    background: #0d0b1e !important;
    border-right: 1px solid rgba(139,92,246,0.2) !important;
}
[data-testid="stSidebar"] > div { padding: 1.2rem 1rem !important; }
[data-testid="stSidebar"] * { color: #cbb8f5 !important; }

/* ── SIDEBAR BRAND ── */
.sb-brand { display:flex; align-items:center; gap:10px; padding-bottom:14px; border-bottom:1px solid rgba(139,92,246,0.2); margin-bottom:14px; }
.sb-brand-icon { font-size:1.6rem; line-height:1; }
.sb-brand-text { font-size:1.05rem; font-weight:800; background:linear-gradient(90deg,#a78bfa,#67e8f9); -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
.sb-online { display:inline-flex; align-items:center; gap:5px; background:rgba(52,211,153,0.1); border:1px solid rgba(52,211,153,0.3); border-radius:999px; padding:2px 9px; font-size:0.72rem; font-weight:600; color:#34d399 !important; margin-top:4px; }
.sb-dot { width:6px; height:6px; border-radius:50%; background:#34d399; display:inline-block; animation:pulse 1.8s infinite; }

/* ── SIDEBAR SECTION LABEL ── */
.sb-label { font-size:0.68rem; font-weight:700; text-transform:uppercase; letter-spacing:0.1em; color:#6d5a9c !important; margin:14px 0 6px; }

/* ── SIDEBAR TOPIC PILLS ── */
.sb-topics { display:flex; flex-direction:column; gap:4px; margin-bottom:4px; }
.sb-topic { display:flex; align-items:center; gap:8px; background:rgba(139,92,246,0.08); border:1px solid rgba(139,92,246,0.18); border-radius:8px; padding:6px 10px; font-size:0.8rem; color:#c4b5fd !important; }
.sb-topic-icon { font-size:0.9rem; flex-shrink:0; }

/* ── SIDEBAR BUTTONS ── */
.stButton > button {
    font-family:'Plus Jakarta Sans',sans-serif !important;
    background:rgba(139,92,246,0.12) !important;
    border:1px solid rgba(139,92,246,0.3) !important;
    color:#c4b5fd !important;
    border-radius:9px !important;
    font-weight:600 !important;
    font-size:0.8rem !important;
    transition:all 0.2s ease !important;
    padding:6px 12px !important;
}
.stButton > button:hover {
    background:rgba(139,92,246,0.28) !important;
    border-color:#a78bfa !important;
    color:#fff !important;
    transform:translateY(-1px) !important;
    box-shadow:0 4px 14px rgba(139,92,246,0.25) !important;
}
/* delete chat button — small icon style */
.del-btn > div > button {
    padding:4px 8px !important;
    background:rgba(239,68,68,0.08) !important;
    border-color:rgba(239,68,68,0.25) !important;
    color:#f87171 !important;
    border-radius:7px !important;
    font-size:0.75rem !important;
    min-height:unset !important;
    line-height:1 !important;
}
.del-btn > div > button:hover {
    background:rgba(239,68,68,0.2) !important;
    border-color:#f87171 !important;
    color:#fff !important;
    transform:none !important;
    box-shadow:none !important;
}

/* history chat item — compact, no gap */
.hist-btn > div > button {
    text-align:left !important;
    background:transparent !important;
    border:none !important;
    border-left:2px solid rgba(139,92,246,0.2) !important;
    color:#9d88cc !important;
    font-size:0.76rem !important;
    padding:4px 8px !important;
    line-height:1.3 !important;
    border-radius:0 6px 6px 0 !important;
    margin:0 !important;
}
.hist-btn > div > button:hover {
    background:rgba(139,92,246,0.1) !important;
    border-left-color:#a78bfa !important;
    color:#e2d9f3 !important;
    transform:none !important;
    box-shadow:none !important;
}
/* remove gap between history rows */
[data-testid="stSidebar"] .stHorizontalBlock { gap:4px !important; margin-bottom:2px !important; }
[data-testid="stSidebar"] [data-testid="column"] { padding:0 !important; }

/* ── DIVIDER ── */
hr { border-color:rgba(139,92,246,0.18) !important; margin:10px 0 !important; }

/* ── MAIN HEADER ── */
.main-header { text-align:center; padding:1.8rem 0 0.4rem; }
.main-header h1 { font-size:1.85rem; font-weight:800; letter-spacing:-0.5px; background:linear-gradient(100deg,#a78bfa 0%,#67e8f9 55%,#6ee7b7 100%); -webkit-background-clip:text; -webkit-text-fill-color:transparent; margin:0 0 6px; }
.main-header p { color:#6b7a99; font-size:0.85rem; margin:0; }

/* ── WELCOME CARD ── */
.welcome-card { background:rgba(139,92,246,0.07); border:1px solid rgba(139,92,246,0.18); border-radius:18px; padding:1.8rem 2rem; text-align:center; margin:1.2rem 0; }
.welcome-card h3 { color:#c4b5fd; font-size:1.25rem; font-weight:700; margin:0 0 6px; }
.welcome-card p { color:#7b8eb3; font-size:0.85rem; margin:0 0 1.2rem; }
.chip-row { display:flex; flex-wrap:wrap; gap:7px; justify-content:center; }
.chip { background:rgba(139,92,246,0.13); border:1px solid rgba(139,92,246,0.3); border-radius:999px; padding:4px 13px; color:#c4b5fd; font-size:0.78rem; font-weight:500; }

/* ── SUGGEST SECTION ── */
.suggest-title { font-size:0.67rem; font-weight:600; text-transform:uppercase; letter-spacing:0.12em; color:#4d3d7a; margin:1rem 0 6px; }
/* suggest buttons: minimal pill-like, single line */
.sug-btn > div > button {
    text-align:left !important;
    background:transparent !important;
    border:1px solid rgba(139,92,246,0.2) !important;
    color:#9d88cc !important;
    border-radius:8px !important;
    font-size:0.79rem !important;
    font-weight:500 !important;
    padding:7px 12px !important;
    line-height:1.35 !important;
    white-space:normal !important;
    height:auto !important;
    min-height:unset !important;
    transition:all 0.18s ease !important;
}
.sug-btn > div > button:hover {
    background:rgba(139,92,246,0.1) !important;
    border-color:rgba(139,92,246,0.5) !important;
    color:#e2d9f3 !important;
    transform:none !important;
    box-shadow:none !important;
}
/* tighten column gaps inside suggest grid */
.sug-grid [data-testid="column"] { padding:0 3px !important; }
.sug-grid { margin-bottom:0.5rem; }

/* ── CHAT MESSAGES ── */
[data-testid="stChatMessage"] { background:transparent !important; padding:0.2rem 0 !important; }

/* user bubble */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) .stMarkdown p,
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-user"]) .stMarkdown {
    background:linear-gradient(135deg,#6d28d9,#4338ca) !important;
    color:#fff !important;
    border-radius:16px 16px 4px 16px !important;
    padding:11px 15px !important;
    display:inline-block !important;
    max-width:82% !important;
}

/* assistant bubble area */
[data-testid="stChatMessage"]:has([data-testid="chatAvatarIcon-assistant"]) {
    background:rgba(139,92,246,0.05) !important;
    border:1px solid rgba(139,92,246,0.12) !important;
    border-radius:14px !important;
    padding:14px 16px !important;
    margin:6px 0 !important;
}

/* ── EXPANDER ── */
[data-testid="stExpander"] > details > summary {
    background:rgba(139,92,246,0.08) !important;
    border:1px solid rgba(139,92,246,0.2) !important;
    border-radius:9px !important;
    color:#a78bfa !important;
    font-size:0.8rem !important;
    padding:8px 12px !important;
}
[data-testid="stExpander"] > details > div {
    background:rgba(11,9,25,0.7) !important;
    border:1px solid rgba(139,92,246,0.15) !important;
    border-top:none !important;
    border-radius:0 0 9px 9px !important;
    padding:10px 14px !important;
}

/* ── CHAT INPUT ── */
[data-testid="stChatInput"] textarea {
    font-family:'Plus Jakarta Sans',sans-serif !important;
    color:#e2d9f3 !important;
    background:rgba(139,92,246,0.06) !important;
    border:1px solid rgba(139,92,246,0.3) !important;
    border-radius:14px !important;
}
[data-testid="stChatInput"]:focus-within textarea {
    border-color:#a78bfa !important;
    box-shadow:0 0 0 3px rgba(167,139,250,0.12) !important;
}

/* ── SCROLLBAR ── */
::-webkit-scrollbar { width:4px; }
::-webkit-scrollbar-track { background:transparent; }
::-webkit-scrollbar-thumb { background:rgba(139,92,246,0.35); border-radius:99px; }

/* ── ANIMATIONS ── */
@keyframes pulse { 0%,100%{opacity:1} 50%{opacity:0.3} }
@keyframes fadeUp { from{opacity:0;transform:translateY(12px)} to{opacity:1;transform:translateY(0)} }
.anim-up { animation:fadeUp 0.5s ease both; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# 3. RECOMMENDED QUESTIONS (berdasarkan dokumen sumber)
# ─────────────────────────────────────────────
QUESTIONS_BY_TOPIC = {
    "kalender": [
        "Kapan batas akhir pengisian KRS Semester Genap 2025/2026?",
        "Kapan jadwal UTS dan UAS Semester Gasal 2025/2026?",
        "Kapan awal perkuliahan Semester Gasal 2025/2026?",
        "Kapan batas akhir pengajuan cuti akademik Semester Genap 2025/2026?",
    ],
    "magang": [
        "Apa saja syarat dan prosedur pendaftaran magang SI Unsika?",
        "Bagaimana format laporan magang yang harus dikumpulkan?",
        "Berapa lama durasi magang yang diwajibkan?",
        "Siapa yang bisa menjadi pembimbing magang dari kampus?",
    ],
    "ta": [
        "Apa saja persyaratan untuk mengajukan Tugas Akhir di Fasilkom?",
        "Bagaimana prosedur pengajuan judul dan pembimbing Tugas Akhir?",
        "Apa format penulisan laporan Tugas Akhir Fasilkom Unsika?",
        "Berapa SKS minimum untuk bisa mengambil Tugas Akhir?",
    ],
    "dosen": [
        "Siapa dosen Fasilkom Unsika beserta nomor teleponnya?",
        "Bagaimana cara menghubungi dosen pembimbing akademik?",
        "Siapa saja dosen yang mengajar mata kuliah Machine Learning?",
        "Dosen mana yang mengajar Rekayasa Perangkat Lunak?",
    ],
    "jadwal": [
        "Kapan jadwal kelas mata kuliah Struktur Data?",
        "Siapa yang mengajar kelas IF-4C di hari Senin?",
        "Di ruang mana kelas Algoritma dan Struktur Data hari Selasa?",
        "Jadwal mata kuliah yang diajar oleh Pak Adhi Rizal hari apa saja?",
    ]
}

# Mengambil 4 pertanyaan acak dari 5 topik yang ada untuk layar utama
RECOMMENDED_QUESTIONS = random.sample(
    [QUESTIONS_BY_TOPIC[t][0] for t in QUESTIONS_BY_TOPIC], 4
)

# Pool semua pertanyaan untuk followup acak
ALL_QUESTIONS = [q for qs in QUESTIONS_BY_TOPIC.values() for q in qs]

# ─────────────────────────────────────────────
# 4. LOAD MODEL (cached)
# ─────────────────────────────────────────────
@st.cache_resource
def load_knowledge_base():
    load_dotenv()
    if not os.getenv("GEMINI_API_KEY"):
        st.error("❌ GEMINI_API_KEY tidak ditemukan di .env!")
        st.stop()
    if not os.path.exists("vectorstore/faiss_index"):
        st.error("❌ Vectorstore belum ada! Jalankan: `python ingest_data.py`")
        st.stop()

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    vectorstore = FAISS.load_local(
        "vectorstore/faiss_index", embeddings, allow_dangerous_deserialization=True
    )
    # Menggunakan pencarian similarity dengan k=20 untuk konteks yang lebih kaya
    retriever = vectorstore.as_retriever(
        search_type="similarity", 
        search_kwargs={"k": 20}
    )
    # Gunakan Gemini versi stabil terbaru
    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

    ctx_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Mengingat riwayat obrolan dan pertanyaan terbaru pengguna yang mungkin merujuk "
         "pada konteks dalam riwayat obrolan tersebut, formulasikan pertanyaan mandiri "
         "(standalone question). JANGAN menjawab, cukup formulasikan ulang jika perlu."),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    history_aware_retriever = create_history_aware_retriever(llm, retriever, ctx_prompt)

    qa_prompt = ChatPromptTemplate.from_messages([
        ("system",
         "Kamu adalah asisten akademik resmi Fasilkom UNSIKA yang cerdas dan ramah. "
         "Gunakan HANYA potongan konteks dokumen berikut untuk menjawab pertanyaan mahasiswa. "
         "ATURAN MENJAWAB:\n"
         "1. Jika pertanyaan mengenai jadwal, sebutkan Hari, Jam (Sesi), Kelas, Mata Kuliah, Dosen, dan Ruang secara lengkap.\n"
         "2. Jangan mencampuradukkan nama dosen dengan nomor telepon yang salah.\n"
         "3. Jawab menggunakan bahasa Indonesia yang baik, terstruktur, dan mudah dibaca (gunakan bullet points jika perlu).\n"
         "4. Jika informasi tidak ada di dalam teks konteks, katakan dengan tegas: "
         "'Maaf, saya tidak menemukan informasi tersebut di dalam dokumen pedoman Fasilkom.' Jangan pernah berasumsi atau mengarang data.\n\n"
         "Konteks Dokumen:\n{context}"),
        MessagesPlaceholder("chat_history"),
        ("human", "{input}"),
    ])
    rag_chain = create_retrieval_chain(
        history_aware_retriever,
        create_stuff_documents_chain(llm, qa_prompt)
    )
    return rag_chain

rag_chain = load_knowledge_base()

# ─────────────────────────────────────────────
# 5. CHAT PERSISTENCE HELPERS
# ─────────────────────────────────────────────
CHAT_DIR = "chat_history"
os.makedirs(CHAT_DIR, exist_ok=True)

def save_chat(chat_id, messages):
    if not messages or not chat_id:
        return
    with open(os.path.join(CHAT_DIR, f"{chat_id}.json"), "w", encoding="utf-8") as f:
        json.dump(messages, f, ensure_ascii=False, indent=2)

def load_chat(chat_id):
    path = os.path.join(CHAT_DIR, f"{chat_id}.json")
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    return []

def get_all_chats():
    chats = []
    for fn in sorted(os.listdir(CHAT_DIR), reverse=True):
        if not fn.endswith(".json"):
            continue
        cid = fn[:-5]
        path = os.path.join(CHAT_DIR, fn)
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if data:
                ts = datetime.fromtimestamp(os.path.getmtime(path)).strftime("%d/%m %H:%M")
                chats.append({"id": cid, "preview": data[0]["content"][:40], "ts": ts, "n": len(data)})
        except:
            pass
    return chats

def delete_chat(chat_id):
    path = os.path.join(CHAT_DIR, f"{chat_id}.json")
    if os.path.exists(path):
        os.remove(path)

# ─────────────────────────────────────────────
# 6. SESSION STATE INIT
# ─────────────────────────────────────────────
for k, v in [("messages", []), ("chat_id", None), ("pending_q", None)]:
    if k not in st.session_state:
        st.session_state[k] = v

# ─────────────────────────────────────────────
# 7. SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    # Brand
    st.markdown("""
    <div class="sb-brand">
        <span class="sb-brand-icon">🎓</span>
        <div>
            <div class="sb-brand-text">Chatbot Akademik</div>
            <span class="sb-online"><span class="sb-dot"></span>&nbsp;Online</span>
        </div>
    </div>""", unsafe_allow_html=True)

    # Action buttons
    c1, c2 = st.columns(2)
    with c1:
        if st.button("＋ Chat Baru", use_container_width=True):
            st.session_state.chat_id = datetime.now().strftime("%Y%m%d_%H%M%S")
            st.session_state.messages = []
            st.rerun()
    with c2:
        if st.button("✕ Hapus", use_container_width=True):
            if st.session_state.chat_id:
                delete_chat(st.session_state.chat_id)
            st.session_state.messages = []
            st.session_state.chat_id = None
            st.rerun()

    # Topics
    st.markdown('<div class="sb-label">📌 Dokumen Tersedia</div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="sb-topics">
        <div class="sb-topic"><span class="sb-topic-icon">📅</span> Kalender Akademik 2025/2026</div>
        <div class="sb-topic"><span class="sb-topic-icon">🏢</span> Panduan Magang SI</div>
        <div class="sb-topic"><span class="sb-topic-icon">📝</span> Panduan Tugas Akhir</div>
        <div class="sb-topic"><span class="sb-topic-icon">👨‍🏫</span> Daftar Dosen Fasilkom</div>
        <div class="sb-topic"><span class="sb-topic-icon">🗓️</span> Jadwal Kelas Fasilkom</div>
    </div>""", unsafe_allow_html=True)

    st.divider()

    # Chat history
    st.markdown('<div class="sb-label">📜 Riwayat Chat</div>', unsafe_allow_html=True)
    all_chats = get_all_chats()
    if all_chats:
        for chat in all_chats:
            active = st.session_state.chat_id == chat["id"]
            rc1, rc2 = st.columns([6, 1])
            with rc1:
                prefix = "▶ " if active else ""
                label = f"{prefix}{chat['preview']}…"
                st.markdown('<div class="hist-btn">', unsafe_allow_html=True)
                if st.button(label, key=f"h_{chat['id']}", use_container_width=True,
                             help=f"{chat['ts']} · {chat['n']} pesan"):
                    st.session_state.chat_id = chat["id"]
                    st.session_state.messages = load_chat(chat["id"])
                    st.rerun()
                st.markdown('</div>', unsafe_allow_html=True)
            with rc2:
                st.markdown('<div class="del-btn">', unsafe_allow_html=True)
                if st.button("✕", key=f"d_{chat['id']}"):
                    delete_chat(chat["id"])
                    if st.session_state.chat_id == chat["id"]:
                        st.session_state.messages = []
                        st.session_state.chat_id = None
                    st.rerun()
                st.markdown('</div>', unsafe_allow_html=True)
    else:
        st.markdown("<p style='color:#3d3558;font-size:0.8rem;'>Belum ada riwayat chat</p>",
                    unsafe_allow_html=True)

    st.divider()
    st.markdown("<p style='color:#3d3558;font-size:0.72rem;text-align:center;'>💾 Chat tersimpan otomatis</p>",
                unsafe_allow_html=True)

# ─────────────────────────────────────────────
# 8. SUGGEST HELPER
# ─────────────────────────────────────────────
def show_suggestions(ctx="welcome"):
    if ctx == "welcome":
        qs = RECOMMENDED_QUESTIONS 
    else:
        # exclude questions already asked
        asked = {m["content"] for m in st.session_state.messages if m["role"] == "user"}
        pool = [q for q in ALL_QUESTIONS if q not in asked]
        if len(pool) < 4:
            pool = ALL_QUESTIONS
        qs = random.sample(pool, 4)

    title = "Coba tanyakan" if ctx == "welcome" else "Pertanyaan lanjutan"
    st.markdown(f'<div class="suggest-title">{title}</div>', unsafe_allow_html=True)
    st.markdown('<div class="sug-grid">', unsafe_allow_html=True)
    cols = st.columns(2)
    for i, q in enumerate(qs):
        with cols[i % 2]:
            st.markdown('<div class="sug-btn">', unsafe_allow_html=True)
            if st.button(q, key=f"sq_{ctx}_{i}_{q[:12]}"):
                st.session_state.pending_q = q
                st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

# ─────────────────────────────────────────────
# 9. MAIN AREA
# ─────────────────────────────────────────────
st.markdown("""
<div class="main-header anim-up">
    <h1>🎓 Asisten Akademik Fasilkom</h1>
    <p>Jawaban berdasarkan dokumen resmi · Pedoman akademik · Jadwal · Magang · Dosen</p>
</div>
""", unsafe_allow_html=True)

chat_area = st.container()

with chat_area:
    if not st.session_state.messages:
        st.markdown("""
        <div class="welcome-card anim-up">
            <h3>👋 Halo, Mahasiswa!</h3>
            <p>Saya siap menjawab pertanyaanmu berdasarkan dokumen resmi Fasilkom Unsika.</p>
            <div class="chip-row">
                <span class="chip">📅 Kalender Akademik</span>
                <span class="chip">🏢 Magang SI</span>
                <span class="chip">📝 Tugas Akhir</span>
                <span class="chip">👨‍🏫 Dosen</span>
                <span class="chip">🗓️ Jadwal Kelas</span>
            </div>
        </div>""", unsafe_allow_html=True)
        show_suggestions("welcome")
    else:
        for msg in st.session_state.messages:
            avatar = "👤" if msg["role"] == "user" else "🎓"
            with st.chat_message(msg["role"], avatar=avatar):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("sources"):
                    with st.expander("📚 Lihat Sumber Sitasi"):
                        for s in msg["sources"]:
                            st.markdown(s)

        if st.session_state.messages[-1]["role"] == "assistant":
            st.markdown("<div style='margin-top:4px'></div>", unsafe_allow_html=True)
            show_suggestions("followup")

# ─────────────────────────────────────────────
# 10. CHAT INPUT & PROCESSING
# ─────────────────────────────────────────────
st.divider()
user_input = st.chat_input("✏️ Ketik pertanyaanmu di sini...")

# Pending from suggestion button
if st.session_state.pending_q:
    user_input = st.session_state.pending_q
    st.session_state.pending_q = None

if user_input:
    if not st.session_state.chat_id:
        st.session_state.chat_id = datetime.now().strftime("%Y%m%d_%H%M%S")

    st.session_state.messages.append({"role": "user", "content": user_input})
    save_chat(st.session_state.chat_id, st.session_state.messages)

    # Re-render all messages
    chat_area.empty()
    with chat_area:
        for msg in st.session_state.messages:
            avatar = "👤" if msg["role"] == "user" else "🎓"
            with st.chat_message(msg["role"], avatar=avatar):
                st.markdown(msg["content"])
                if msg["role"] == "assistant" and msg.get("sources"):
                    with st.expander("📚 Lihat Sumber Sitasi"):
                        for s in msg["sources"]:
                            st.markdown(s)

    # Build LangChain history
    history = []
    for m in st.session_state.messages[:-1]:
        if m["role"] == "user":
            history.append(HumanMessage(content=m["content"]))
        elif m["role"] == "assistant":
            history.append(AIMessage(content=m["content"]))

    # AI response
    with chat_area:
        with st.chat_message("assistant", avatar="🎓"):
            with st.spinner("🔍 Mencari di dokumen akademik..."):
                try:
                    resp = rag_chain.invoke({"input": user_input, "chat_history": history})
                    answer = resp["answer"]
                    st.markdown(answer)

                    citations = []
                    seen = set()
                    for doc in resp.get("context", []):
                        fname = os.path.basename(doc.metadata.get("source", "Dokumen Akademik"))
                        snippet = doc.page_content[:120].replace("\n", " ")
                        key = f"{fname}-{snippet[:30]}"
                        if key not in seen:
                            citations.append(f"- **{fname}**\n> *\"{snippet}...\"*")
                            seen.add(key)

                    if citations:
                        with st.expander("📚 Lihat Sumber Sitasi"):
                            for c in citations:
                                st.markdown(c)

                    st.session_state.messages.append({
                        "role": "assistant", "content": answer, "sources": citations
                    })
                    save_chat(st.session_state.chat_id, st.session_state.messages)
                    st.rerun()

                except Exception as e:
                    st.error(f"❌ Terjadi kesalahan: {e}")