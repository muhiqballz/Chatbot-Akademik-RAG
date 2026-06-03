import streamlit as st
import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.chains import create_history_aware_retriever, create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

# --- 1. Konfigurasi Halaman Tampilan Web ---
st.set_page_config(page_title="Chatbot Akademik RAG", page_icon="🤖", layout="centered")

st.title("🤖 Chatbot Akademik Fasilkom")
st.markdown("Tanyakan apa saja seputar pedoman akademik, jadwal kelas, panduan magang, atau informasi dosen (Format Dokumen: Teks/.txt).")
st.divider()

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

# --- 3. Memori Obrolan (Session State) ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Tampilkan riwayat obrolan sebelumnya di layar browser
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and "sources" in msg and msg["sources"]:
            with st.expander("📚 Lihat Sumber Sitasi"):
                for source in msg["sources"]:
                    st.markdown(source)

# --- 4. Kolom Input Pertanyaan Mahasiswa ---
if pertanyaan := st.chat_input("Ketik pertanyaan Anda di sini..."):
    # Tampilkan pertanyaan pengguna ke layar
    st.session_state.messages.append({"role": "user", "content": pertanyaan})
    with st.chat_message("user"):
        st.markdown(pertanyaan)

    # Mempersiapkan format Chat History untuk LangChain internal memory
    chat_history = []
    for msg in st.session_state.messages[:-1]: # Ambil semua riwayat kecuali pertanyaan terakhir yang baru diketik
        if msg["role"] == "user":
            chat_history.append(HumanMessage(content=msg["content"]))
        elif msg["role"] == "assistant":
            chat_history.append(AIMessage(content=msg["content"]))

    # Proses pencarian dokumen (Retrieval) dan generasi jawaban oleh Gemini (Generation)
    with st.chat_message("assistant"):
        with st.spinner("⏳ Mencari di berbagai file teks panduan..."):
            try:
                # Mengirim input pertanyaan beserta objek riwayat chat resmi ke RAG chain
                response = rag_chain.invoke({"input": pertanyaan, "chat_history": chat_history})
                jawaban_ai = response["answer"]
                
                # Tampilkan jawaban utama chatbot
                st.markdown(jawaban_ai)

                # Ekstrak Informasi Metadata untuk Sitasi File .txt (Tanpa nomor halaman)
                daftar_sitasi = []
                if "context" in response and response["context"]:
                    with st.expander("📚 Lihat Sumber Sitasi"):
                        # Menggunakan set untuk menghindari duplikasi sitasi dari file teks yang sama
                        file_tercetak = set()
                        for doc in response["context"]:
                            # Mengambil nama file teks asli secara dinamis (.txt)
                            nama_file = os.path.basename(doc.metadata.get('source', 'Dokumen Akademik'))
                            kutipan = doc.page_content[:120].replace('\n', ' ')
                            
                            # Format tampilan sitasi disesuaikan khusus untuk file teks biasa
                            teks_sitasi = f"- **Sumber: {nama_file}**\n> *\"{kutipan}...\"*"
                            
                            # Cek duplikasi tampilan teks agar tidak terlalu panjang
                            key_check = f"{nama_file}-{kutipan[:30]}"
                            if key_check not in file_tercetak:
                                st.markdown(teks_sitasi)
                                daftar_sitasi.append(teks_sitasi)
                                file_tercetak.add(key_check)

                # Simpan jawaban beserta sitasinya ke memori session web
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": jawaban_ai,
                    "sources": daftar_sitasi
                })

            except Exception as e:
                st.error(f"❌ Terjadi kesalahan sistem: {e}")