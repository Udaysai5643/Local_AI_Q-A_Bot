# Local_AI_Q-A_Bot
# 📄 Local AI Q&A Bot  

**Local AI Q&A Bot** is a Streamlit-based application that lets you **chat with your documents** (PDF, TXT, Markdown).  
It uses **LangChain**, **ChromaDB**, and **Ollama** to process files, create embeddings, and answer your questions using local LLMs.  

---

## 🚀 Features
- 📂 Upload and chat with **PDF, TXT, or Markdown** files.  
- ⚡ Local embeddings with **nomic-embed-text** (via Ollama).  
- 🤖 Choose between **Mistral** or **LLaMA 2** models.  
- 💬 Conversation memory for continuous Q&A.  
- 📚 Shows retrieved **source documents**.  
- ⏱️ Displays response latency.  

---

## 🛠️ Installation  

### 1. Clone the repository
```bash
git clone https://github.com/your-username/local-ai-qa-bot.git
cd local-ai-qa-bot
#Create a virtual environment
python -m venv venv 
source venv/bin/activate   # macOS/Linux
venv\Scripts\activate      # Windows
#Install dependencies
pip install -r requirements.txt
#Pull the required models:
ollama pull mistral
ollama pull llama2
ollama pull nomic-embed-text
#Run the app:
streamlit run app.py
