# Local RAG Pipeline with Incremental Indexing

This project provides a robust, local-only Retrieval-Augmented Generation (RAG) pipeline. It uses a Sentence Transformer model for creating embeddings, FAISS for efficient similarity search, and a local LLM via Ollama for generation. The system is designed for continuous use, featuring an incremental indexing system and a file watcher that automatically processes new or modified documents.

## Features

- **Local & Private**: All models and data are handled locally. No data is sent to external services.
- **Incremental Indexing**: The FAISS index is updated incrementally. The system intelligently processes only new or changed documents, avoiding redundant work.
- **Content Deduplication**: Document chunks are hashed to prevent duplicate entries in the index.
- **Automatic File Watching**: A background worker monitors a `docs/` directory for any file changes (creations, modifications) and automatically updates the index.
- **Broad Document Support**: Extracts text from various file formats:
  - `.pdf`
  - `.docx`
  - `.pptx`
  - `.xlsx`
  - `.txt`
  - `.zip` (archives are automatically extracted)
- **Robust Configuration**: All key parameters (model names, paths, etc.) are managed via environment variables with sensible defaults.
- **Safe Index Rebuilding**: Includes a command to safely and completely rebuild the vector index, which is useful for purging content from deleted files or upgrading the embedding model.

---

## Prerequisites

Before you begin, ensure you have the following installed:

1. **Python 3.9+**: Make sure Python and `pip` are available in your terminal.
2. **Ollama**: The Ollama application must be installed and running. You can download it from [ollama.com](https://ollama.com).
3. **A Local LLM**: You need to have at least one language model pulled through Ollama.
   ```bash
   # Example: Pull the Llama 3.1 8B Instruct model
   ollama pull llama3.1:8b-instruct
   ```

---

## Installation

1. **Clone the Repository**:

   ```bash
   git clone https://github.com/himanshu120400/Local-RAG-Pipeline.git
   cd Local-RAG-Pipeline
   ```
2. **Create a Virtual Environment** (Recommended):

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows, use `venv\Scripts\activate`
   ```
3. **Install Dependencies**:
   Create a `requirements.txt` file with the following command:

   ```
   pip freeze > requirements.txt   
   ```

   ```txt
   sentence-transformers
   langchain
   faiss-cpu # or faiss-gpu if you have a compatible GPU
   numpy
   requests
   PyMuPDF
   python-docx
   python-pptx
   openpyxl
   watchdog
   ```

   Then, install the packages :

   ```bash
   pip install -r requirements.txt
   ```
4. **Download the Embedding Model**:
   This project is configured to use a local Sentence Transformer model for creating embeddings. Run the following Python script **once** to download and save it.

   **`download_model.py`**

   ```python
   from sentence_transformers import SentenceTransformer
   import os

   # Define the model name and local save path
   model_name = "BAAI/bge-large-en-v1.5"
   save_path = "models/bge-large-en-v1.5"

   os.makedirs(save_path, exist_ok=True)
   print(f"Downloading {model_name}...")

   model = SentenceTransformer(model_name)
   model.save(save_path)

   print(f"Model saved locally at: {save_path}")
   ```

   Execute the script from your terminal:

   ```bash
   python download_model.py
   ```

---

## Usage

1. **Add Documents**: Place all your source documents inside the `docs/` directory. If the directory does not exist, it will be created automatically.
2. **Run the Application**:
   Start the main script from your terminal. It will perform an initial scan of the `docs/` directory and build the first version of your index.

   ```bash
   python main.py
   ```
3. **Interact with the CLI**:
   Once the initial indexing is complete, you will see an input prompt. You have several options:

   - **Ask a Question**: Type your question and press Enter. The script will retrieve relevant context and generate an answer.

     ```
     Ask a question (type 'exit', 'watch', or 'reindex'): What are the company's enterprise policies?
     ```
   - **Watch for File Changes**: Type `watch` to activate the real-time file watcher. The script will monitor the `docs/` folder. If you add, modify, or save a file in this folder (or extract a zip), the index will be automatically updated in the background. Press `Ctrl+C` to stop watching and return to the main prompt.

     ```
     Ask a question (type 'exit', 'watch', or 'reindex'): watch
     ```
   - **Force a Re-index**: Type `reindex` to delete the existing index and rebuild it from scratch based on the current contents of the `docs/` folder. This is the recommended way to handle file deletions, as it purges all content from files that no longer exist.

     ```
     Ask a question (type 'exit', 'watch', or 'reindex'): reindex
     ```
   - **Exit**: Type `exit` to close the application.

---

## Configuration

The application is configured using environment variables. You can set these in your terminal before running the script or place them in a `.env` file (if you add a library like `python-dotenv`).

- **`DOCS_ROOT`**: The path to your documents folder. Default: `docs`
- **`INDEX_PATH`**: The file path for the FAISS index. Default: `docs.index`
- **`META_PATH`**: The file path for the metadata pickle file. Default: `metadata.pkl`
- **`EMBEDDING_MODEL_NAME`**: The local path to the Sentence Transformer model. Default: `models/bge-large-en-v1.5`
- **`LLM_MODEL_NAME`**: The name of the Ollama model to use for generation. Default: `llama3.1:8b-instruct`
- **`OLLAMA_URL`**: The URL for the Ollama API. Default: `http://127.0.0.1:11434/api/generate`

**Example of running with custom environment variables:**

```bash
export LLM_MODEL_NAME="mistral:latest"
python main.py
```
