# from langchain import PromptTemplate
# from langchain.chains import RetrievalQA
# from langchain.llms import CTransformers
# from langchain.schema import Document
# from pydantic import BaseModel, Field
# from typing import Callable, List
# from helper import load_pdf, text_splits, create_and_save_faiss_index, load_faiss_index
import os
import numpy as np
from langchain.chains.retrieval_qa.base import BaseRetriever
# class MyCustomRetriever(BaseRetriever):
#     search_function: Callable[[str, int], List[str]] = Field(..., exclude=True)

#     def __init__(self, search_function: Callable[[str, int], List[str]]):
#         super().__init__()
#         self.search_function = search_function

#     def _get_relevant_documents(self, query: str) -> List[Document]:
#         search_results = self.search_function(query, k=2)
#         processed_data = [Document(page_content=result[0], metadata={"score": result[1]}) for result in search_results]
#         return processed_data

# def create_qa_model():
#     index_path = "faiss_index/index.faiss"
#     texts_path = "faiss_index/texts.pkl"

#     # Check if the FAISS index and texts exist
#     if os.path.exists(index_path) and os.path.exists(texts_path):
#         # Load the FAISS index and texts
#         index, texts, embeddings_model = load_faiss_index(index_path, texts_path)
#     else:
#         # Load and process the PDF data
#         extracted_data = load_pdf("S:/Projects/Medical-Chat-Bot/Data")
#         text_chunks = text_splits(extracted_data)

#         # Create and save the FAISS index and texts
#         index, texts, embeddings_model = create_and_save_faiss_index(text_chunks, index_path, texts_path)

#     def search(query: str, k: int = 2):
#         query_embedding = embeddings_model.encode([query], convert_to_tensor=False)
#         query_embedding = np.array(query_embedding).astype('float32')
#         distances, indices = index.search(query_embedding, k)
#         results = [(texts[i], distances[0][j]) for j, i in enumerate(indices[0])]
#         return results

#     custom_retriever = MyCustomRetriever(search_function=search)

#     llm = CTransformers(
#         model="S:/Projects/Medical-Chat-Bot/Model/llama-2-7b-chat.ggmlv3.q4_0.bin",
#         model_type="llama",
#         config={'max_new_tokens': 512, 'temperature': 0.8}
#     )

#     prompt_template = """
#     Use the following pieces of information to answer the user's question.
#     If you don't know the answer, just say that you don't know, don't try to make up an answer.

#     Context: {context}
#     Question: {question}

#     Only return the helpful answer below and nothing else.
#     Helpful answer:
#     """

#     PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
#     chain_type_kwargs = {"prompt": PROMPT}

#     qa = RetrievalQA.from_chain_type(
#         llm=llm,
#         chain_type="stuff",
#         retriever=custom_retriever,
#         return_source_documents=True,
#         chain_type_kwargs=chain_type_kwargs
#     )
#     return qa

from langchain import PromptTemplate
from langchain.chains import RetrievalQA
from langchain.llms import CTransformers
from langchain.schema import Document
from pydantic import BaseModel, Field
from typing import Callable, List
from helper import load_pdf, text_splits, create_and_save_faiss_index, load_faiss_index
import logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class MyCustomRetriever(BaseRetriever):
    search_function: Callable[[str, int], List[str]] = Field(..., exclude=True)

    def __init__(self, search_function: Callable[[str, int], List[str]]):
        super().__init__()
        self.search_function = search_function

    def _get_relevant_documents(self, query: str) -> List[Document]:
        search_results = self.search_function(query, k=2)
        processed_data = [Document(page_content=result[0], metadata={"score": result[1]}) for result in search_results]
        return processed_data

def create_qa_model():
    index_path = "faiss_index/index.faiss"
    texts_path = "faiss_index/texts.pkl"

    # Check if the FAISS index and texts exist
    if os.path.exists(index_path) and os.path.exists(texts_path):
        logging.info("Loading existing FAISS index and texts")
        index, texts, embeddings_model = load_faiss_index(index_path, texts_path)
    else:
        logging.info("Creating new FAISS index and texts")
        extracted_data = load_pdf("S:/Projects/Medical-Chat-Bot/Data")
        text_chunks = text_splits(extracted_data)
        index, texts, embeddings_model = create_and_save_faiss_index(text_chunks, index_path, texts_path)

    def search(query: str, k: int = 2):
        logging.info("Performing search for query: %s", query)
        query_embedding = embeddings_model.encode([query], convert_to_tensor=False)
        query_embedding = np.array(query_embedding).astype('float32')
        distances, indices = index.search(query_embedding, k)
        results = [(texts[i], distances[0][j]) for j, i in enumerate(indices[0])]
        logging.info("Search completed with %d results", len(results))
        return results

    custom_retriever = MyCustomRetriever(search_function=search)

    llm = CTransformers(
        model="S:/Projects/Medical-Chat-Bot/Model/llama-2-7b-chat.ggmlv3.q4_0.bin",
        model_type="llama",
        config={'max_new_tokens': 512, 'temperature': 0.8}
    )

    prompt_template = """
    Use the following pieces of information to answer the user's question.
    If you don't know the answer, just say that you don't know, don't try to make up an answer.

    Context: {context}
    Question: {question}

    Only return the helpful answer below and nothing else.
    Helpful answer:
    """

    PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    chain_type_kwargs = {"prompt": PROMPT}

    qa = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=custom_retriever,
        return_source_documents=True,
        chain_type_kwargs=chain_type_kwargs
    )

    logging.info("QA model created successfully")
    return qa
