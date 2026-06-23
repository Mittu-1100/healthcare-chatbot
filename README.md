# Healthcare Support Chatbot

## Overview

Healthcare Support Chatbot is an AI-powered medical assistance system developed using Retrieval-Augmented Generation (RAG). The chatbot retrieves relevant information from a medical knowledge base and generates context-aware responses using a Large Language Model (LLM).

The project combines semantic search, vector databases, and generative AI to provide healthcare-related information through an interactive web interface.

---

## Features

* AI-powered healthcare assistance
* Retrieval-Augmented Generation (RAG) architecture
* Semantic search using FAISS vector database
* Context-aware response generation
* Interactive chatbot interface
* Fast information retrieval from medical documents
* Flask-based web application
* Integration with Hugging Face Embeddings and LLaMA

---

## Technology Stack

### Backend

* Python
* Flask

### AI & Machine Learning

* LangChain
* Hugging Face Embeddings
* LLaMA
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
healthcare-chatbot/
│
├── src/
│   └── prompt.py
│
├── static/
│   ├── nurse.png
│   ├── script.js
│   ├── send.png
│   └── style.css
│
├── templates/
│   ├── index.html
│   ├── doc.jpg
│   └── nurse.png
│
├── app.py
├── helper.py
├── requirements.txt
├── README.md
└── .gitignore
```

---

## System Architecture

1. User submits a healthcare-related query.
2. The query is converted into vector embeddings.
3. FAISS retrieves the most relevant medical context.
4. Retrieved context is passed to the LLaMA model.
5. The model generates a contextual response.
6. The response is displayed through the chatbot interface.

---

## Installation

### Clone Repository

```bash
git clone https://github.com/Mittu-1100/healthcare-chatbot.git
cd healthcare-chatbot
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

## Project Status

🚧 This project is currently available for local execution only and has not been deployed to a public hosting platform.

To run the application, clone the repository, install the required dependencies, and execute the application locally.

---

## Screenshots

Add screenshots of the application here.

### Home Page

![Home Page](screenshots/home.png)

### Chat Interface

![Chat Interface](screenshots/chat-interface.png)

### Response Generation

![Response Generation](screenshots/response.png)

---

## Note

This repository does not include:

* Medical dataset files
* FAISS index files
* LLaMA model files

These files were excluded due to their large size. To run the complete project, users must generate the FAISS index and provide the required model files separately.

---

## Future Enhancements

* Voice-based interaction
* Multi-language support
* Appointment booking integration
* Enhanced medical knowledge base
* Cloud deployment
* Improved response accuracy

---

## Disclaimer

This project is intended for educational and research purposes only. It should not be considered a substitute for professional medical advice, diagnosis, or treatment.

Always consult qualified healthcare professionals for medical concerns.

---

## Author

**Iruvaram Giriprakash Mithilesh**

B.Tech Computer Science Engineering

Healthcare Support Chatbot Project
