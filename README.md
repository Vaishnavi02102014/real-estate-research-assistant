<h1 align="center">🏠 Real Estate Research Assistant</h1>

<p align="center">
  <b>An AI-powered tool for extracting, analyzing, and querying real estate information using state-of-the-art language models.</b>
  <br><br>
  Built with <b>LangChain</b> · <b>Groq’s Llama 3.3</b> · <b>HuggingFace Embeddings</b> · <b>Chroma</b> · <b>Streamlit</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.11%2B-blue?logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/Framework-LangChain-blue?logo=chainlink&logoColor=white" />
  <img src="https://img.shields.io/badge/LLM-Groq%20Llama3.3-orange?logo=groq&logoColor=white" />
  <img src="https://img.shields.io/badge/UI-Streamlit-green?logo=streamlit&logoColor=white" />
  <img src="https://img.shields.io/badge/Vector%20Store-Chroma-purple?logo=databricks&logoColor=white" />
</p>

---

<!-- ## 🌐 Live Demo
🔗 [Try the Real Estate Research Assistant](https://real-estate-research-assistant-jgtjw2vhgtqseqm7apprnav.streamlit.app)

--- -->
## 🌍 Overview

The **Real Estate Research Assistant** is an AI-based research system that processes web data related to **real estate**, such as property reports, investment articles, or housing news.  
It allows users to **ask natural-language questions** about the processed content and get accurate, context-aware answers — all powered by a **Retrieval-Augmented Generation (RAG)** pipeline.

---

## 🧠 What It Does

- 🔗 Takes in **real estate-related URLs**
- 🧩 Extracts, splits, and embeds text using **HuggingFace embeddings**
- 💾 Stores vector representations locally in **Chroma**
- 💬 Retrieves contextually relevant chunks using **LangChain’s retriever**
- 🧠 Generates accurate responses using **Groq’s Llama 3.3 LLM**
- 🎨 Provides an intuitive **Streamlit web interface**

---

## 🖼️ Preview

Below is a sample view of the application interface 👇

![App Preview](assets/app_preview.png)

---

## ⚙️ Architecture
```bash
User Query
↓
Retriever (ChromaDB)
↓
LLM (Groq Llama 3.3)
↓
Answer Generation
↓
Display via Streamlit
```

---

## 🚀 Features

| Feature | Description |
|----------|-------------|
| 🧠 **RAG-based Pipeline** | Combines retrieval + generation for accurate responses |
| 🧾 **Web Data Loader** | Extracts text from user-provided URLs |
| 💬 **Contextual Q&A** | Uses Llama 3.3 for natural language question answering |
| 💾 **Local Vector Storage** | Uses **Chroma** to store and retrieve embeddings |
| 🎨 **Modern Streamlit UI** | Clean and easy-to-use frontend |
| 🧰 **Modular Design** | Easy to extend for other domains beyond real estate |

---

## 🏗️ Installation & Setup

### 1️⃣ Clone the repository
```bash
git clone <your-repo-url>
cd real_estate_assistant
```
### 2️⃣ Create and activate a virtual environment
For Windows:
```bash
python -m venv venv
venv\Scripts\activate
```
For macOS/Linux:
```bash
python3 -m venv venv
source venv/bin/activate
```
### 3️⃣ Install dependencies
```bash
pip install -r requirements.txt
```
### 4️⃣ Set up environment variables
Create a .env file in your root directory and add:
```bash
GROQ_API_KEY=your_groq_api_key_here
```
🗝️ You can get your API key from https://console.groq.com/keys

## ▶️ Running the App
To launch the Streamlit app, run:
```bash
streamlit run main.py
```
## 💡 How to Use

The web app will open in your browser once the setup is complete.

- On the sidebar, you can input **real estate–related URLs** directly.  
- Click **“📄 Process URLs”** to start scraping and embedding the data.  
- The system will:
  - Perform text extraction and splitting.  
  - Generate **embeddings** using HuggingFace’s embedding model.  
  - Store them locally in **Chroma**.  
- After processing, you can ask a **natural-language question** related to those URLs.  
- The assistant retrieves the most relevant chunks and generates an **accurate, context-aware answer** using **Groq’s Llama 3.3**.  

**Example:**
- “What are the top real estate investment cities in India?”  
- “How did the housing market perform in 2024?”  
- “Which government policies are promoting affordable housing?”  

> 🧠 The more relevant the URLs you provide, the better and more specific the AI’s answers will be.

---

## 🧰 Tech Stack

| Component | Technology |
|------------|-------------|
| **Language Model (LLM)** | Groq’s Llama 3.3 |
| **Framework** | LangChain |
| **Embeddings** | HuggingFace (Alibaba-NLP/gte-base-en-v1.5) |
| **Vector Store** | Chroma |
| **Frontend** | Streamlit |
| **Environment Management** | Python-dotenv |

---
---

## 🏙️ Example Use Cases

- 🏗️ Summarize **real estate market trends** from reports.  
- 🏘️ Compare **property growth** across cities.  
- 💰 Identify **profitable real estate investment opportunities**.  
- ⚖️ Analyze **government housing schemes** or policy updates.  
- 🌱 Explore **sustainable and smart city initiatives**.  

---

## 💬 Example Questions

Try asking these after URLs are processed:

- “What are the top emerging real estate investment cities in 2025?”  
- “Which regions have the most affordable housing policies?”  
- “How did India’s residential market perform post-2024?”  
- “What policies encourage sustainable building development?”  
- “Which cities are projected for high real estate ROI next year?”  

---
## 🧑‍💻 Author

**Vaishnavi Upadhyay**  
✨ Built for research and educational purposes

---
