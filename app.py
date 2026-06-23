import os
import numpy as np
import logging
from typing import Callable, List
from flask import Flask, request, jsonify, render_template
from langchain_core.prompts import PromptTemplate
from langchain_core.documents import Document
from langchain.chains import RetrievalQA
from langchain_community.llms.ctransformers import CTransformers
from langchain.vectorstores.faiss import FAISS
from langchain.schema import BaseRetriever
from langchain_huggingface import HuggingFaceEmbeddings
from helper import load_pdf, text_splits, create_and_save_faiss_index, load_faiss_index

app = Flask(__name__)
logging.basicConfig(level=logging.INFO)

# Custom Retriever
class MyCustomRetriever(BaseRetriever):
    search_function: Callable[[str, int], List[tuple]]

    def __init__(self, search_function: Callable[[str, int], List[tuple]]):
        super().__init__(search_function=search_function)

    def _get_relevant_documents(self, query: str) -> List[Document]:
        results = self.search_function(query, k=1)
        return [Document(page_content=r[0], metadata={"score": r[1]}) for r in results]

    class Config:
        arbitrary_types_allowed = True

# QA model
def create_qa_model():
    index_path = "D:/Mini Project/Medibot/Medibot/faiss_index/index.faiss"
    texts_path = "D:/Mini Project/Medibot/Medibot/faiss_index/texts.pkl"
    data_folder = "D:/Mini Project/Medibot/Medibot/Data/"

    embeddings_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-mpnet-base-v2")

    if os.path.exists(index_path) and os.path.exists(texts_path):
        logging.info("🔁 Loading FAISS index")
        index, texts, _ = load_faiss_index(index_path, texts_path)
    else:
        logging.info("📄 Creating FAISS index from PDF")
        documents = load_pdf(data_folder)
        chunks = text_splits(documents)
        index, texts, _ = create_and_save_faiss_index(chunks, index_path, texts_path)

    def search_fn(query: str, k: int = 1):
        query_embedding = embeddings_model.embed_query(query)
        query_embedding = np.array([query_embedding]).astype('float32')
        distances, indices = index.search(query_embedding, k)
        return [(texts[i], distances[0][j]) for j, i in enumerate(indices[0])]

    retriever = MyCustomRetriever(search_function=search_fn)

    llm = CTransformers(
        model="D:/Mini Project/Medibot/Medibot/Model/llama-2-7b-chat.ggmlv3.q4_0.bin",
        model_type="llama",
        config={
            "max_new_tokens": 150,
            "temperature": 0.4,
            "context_length": 512,
        }
    )

    prompt = PromptTemplate(
        input_variables=["context", "question"],
        template="""
You are a warm and helpful medical assistant chatbot. Use the following medical information to answer user questions.

If the user's question is unrelated to health or medical information, respond politely: 
"I'm here to assist with health-related queries. Let me know how I can help you medically."

Context: {context}
Question: {question}

Helpful Answer:
"""
    )

    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retriever,
        chain_type="stuff",
        return_source_documents=False,
        chain_type_kwargs={"prompt": prompt}
    )

    return qa

# Initialize model
qa_model = create_qa_model()

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/ask", methods=["POST"])
def ask():
    if not qa_model:
        return jsonify({"error": "Model not loaded"}), 500

    try:
        user_input = request.json.get("query", "")
        if not user_input:
            return jsonify({"error": "Empty query"}), 400

        # Greeting handling
        if user_input.strip().lower() in ["hi", "hello", "hey", "good morning", "good evening"]:
            return jsonify({"answer": "Hello! I'm your medical assistant. How can I support your health-related questions today?"})

        result = qa_model.invoke({"query": user_input})
        return jsonify({"answer": result["result"]})

    except Exception as e:
        logging.exception("Error processing query")
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(debug=True)
