import os
import faiss
import numpy as np
import logging
import pickle
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')


def load_pdf(data_path):
    logging.info("📄 Loading PDFs from directory: %s", data_path)
    loader = DirectoryLoader(data_path, glob="*.pdf", loader_cls=PyPDFLoader)
    documents = loader.load()
    logging.info("✅ Loaded %d documents", len(documents))
    return documents


def text_splits(documents):
    logging.info("✂️ Splitting documents into chunks")
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=20)
    chunks = splitter.split_documents(documents)
    logging.info("✅ Created %d chunks", len(chunks))
    return chunks


def create_and_save_faiss_index(text_chunks, index_path="faiss_index/index.faiss", texts_path="faiss_index/texts.pkl"):
    logging.info("🧠 Creating FAISS index")

    embeddings_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
    texts = [t.page_content for t in text_chunks]
    embeddings = [embeddings_model.embed_query(text) for text in texts]  # embed_query is correct here

    # Convert to FAISS-compatible array
    embedding_matrix = np.array(embeddings).astype('float32')
    dim = embedding_matrix.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embedding_matrix)

    # Save FAISS index
    os.makedirs(os.path.dirname(index_path), exist_ok=True)
    faiss.write_index(index, index_path)
    logging.info("✅ FAISS index saved to %s", index_path)

    # Save texts only (not the model!)
    with open(texts_path, 'wb') as f:
        pickle.dump(texts, f)
    logging.info("✅ Text chunks saved to %s", texts_path)

    return index, texts, embeddings_model


def load_faiss_index(index_path="faiss_index/index.faiss", texts_path="faiss_index/texts.pkl"):
    logging.info("📥 Loading FAISS index from %s", index_path)
    index = faiss.read_index(index_path)
    logging.info("✅ FAISS index loaded")

    logging.info("📥 Loading texts from %s", texts_path)
    with open(texts_path, 'rb') as f:
        texts = pickle.load(f)

    embeddings_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")
    logging.info("✅ Embedding model loaded again (not from pickle)")

    return index, texts, embeddings_model
