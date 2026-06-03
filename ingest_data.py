import os
from dotenv import load_dotenv
# Mengubah loader dari PDF ke DirectoryLoader dan TextLoader
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

load_dotenv()

def create_vector_db():
    print("1. Membaca semua dokumen (.txt) di folder data/...")
    data_dir = "data/" 

    if not os.path.exists(data_dir):
        print(f"❌ Error: Folder tidak ditemukan di '{data_dir}'")
        return

    try:
        # MODIFIKASI: Membaca file .txt menggunakan DirectoryLoader dan TextLoader
        # Menggunakan encoding='utf-8' agar karakter teks terbaca dengan aman
        loader = DirectoryLoader(
            data_dir, 
            glob="**/*.txt", 
            loader_cls=TextLoader, 
            loader_kwargs={'encoding': 'utf-8'}
        )
        documents = loader.load()
        print(f"   Berhasil memuat {len(documents)} file teks.")
    except Exception as e:
        print(f"❌ Error membaca file teks: {e}")
        return

    if len(documents) == 0:
        print("❌ Tidak ada dokumen .txt yang terbaca di folder data/.")
        return

    print("2. Chunking teks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=3000, chunk_overlap=500)
    chunks = text_splitter.split_documents(documents)
    print(f"   Total: {len(chunks)} chunks")

    if len(chunks) == 0:
        print("❌ Tidak ada teks yang terbaca untuk di-chunking.")
        return

    print("3. Membuat embeddings...")
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2")

    print("4. Menyimpan ke FAISS...")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    os.makedirs("vectorstore", exist_ok=True)
    vectorstore.save_local("vectorstore/faiss_index")
    print("✅ Selesai! Vectorstore berhasil menyimpan semua dokumen teks.")

if __name__ == "__main__":
    create_vector_db()