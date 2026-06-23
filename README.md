# Healthcare Support Chatbot

## Overview

The Healthcare Support Chatbot is an AI-powered medical assistance system that provides healthcare-related information using Retrieval-Augmented Generation (RAG). The chatbot retrieves relevant information from a medical knowledge base and generates accurate, context-aware responses using a Large Language Model (LLM).

The project is designed to assist users in obtaining healthcare information through a conversational interface while leveraging modern AI technologies such as LangChain, FAISS, Hugging Face Embeddings, and LLaMA.

---

## Features

* Medical query assistance through a conversational chatbot
* Retrieval-Augmented Generation (RAG) architecture
* Semantic search using FAISS vector database
* Context-aware response generation
* User-friendly web interface
* Fast document retrieval and response generation
* Integration with Hugging Face embedding models
* Flask-based backend implementation

---

## Technology Stack

### Backend

* Python
* Flask

### AI & Machine Learning

* LangChain
* Hugging Face Embeddings
* LLaMA (Large Language Model)
* CTransformers

### Vector Database

* FAISS (Facebook AI Similarity Search)

### Frontend

* HTML
* CSS
* JavaScript

---

## Project Structure

```text
Healthcare-Chatbot/
│
├── src/
├── static/
├── templates/
│
├── app.py
├── helper.py
├── requirements.txt
└── .gitignore
```

---

## System Architecture

1. User submits a healthcare-related query.
2. The query is converted into vector embeddings.
3. FAISS retrieves the most relevant medical context.
4. Retrieved information is provided to the LLaMA model.
5. The model generates a contextual response.
6. The response is displayed through the web interface.

---

## Installation

### Clone Repository

```bash
git clone https://github.com/Mittu-1100/healthcare-chatbot.git
cd healthcare-chatbot
```

### Create Virtual Environment

```bash
python -m venv venv
```

### Activate Virtual Environment

Windows:

```bash
venv\Scripts\activate
```

Linux/macOS:

```bash
source venv/bin/activate
```

### Install Dependencies

```bash
pip install -r requirements.txt
```

### Run Application

```bash
python app.py
```

---

## Future Enhancements

* Voice-based interaction
* Multi-language support
* Medical appointment integration
* Real-time healthcare APIs
* Enhanced medical knowledge base
* Cloud deployment

---

## Disclaimer

This project is intended for educational and research purposes only. It should not be used as a substitute for professional medical advice, diagnosis, or treatment.

---

## Author

**Mithilesh I.G.P**

B.Tech Computer Science Engineering

Healthcare Support Chatbot Project
