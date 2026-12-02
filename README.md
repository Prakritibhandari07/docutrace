DocuTrace
Search. Compare. Trace the Evidence.
DocuTrace is an AI-powered document intelligence application that helps users search PDF documents, ask natural-language questions, and compare information across multiple documents using evidence-backed answers.
Built with Python and Streamlit, DocuTrace uses Retrieval-Augmented Generation (RAG), ChromaDB vector search with MiniLM sentence embeddings. It supports local language model inference through Ollama and hosted inference through OpenRouter to generate answers grounded in document content, with supporting evidence and page-level citations.
Key Features
PDF Document Processing: Upload and process PDF documents for searchable content.
Semantic Search: Retrieve relevant document passages using vector embeddings.
AI-Powered Question Answering: Ask natural-language questions about selected documents.
Evidence-Backed Responses: Display supporting passages and page-level citations alongside generated answers.
Evidence Verification: Evaluate answer claims against retrieved document evidence.
Multi-Document Comparison: Compare information across multiple documents using retrieved evidence.
Document Library: Manage and reuse indexed documents.

Live Demo: https://docutrace-8rsvw8fsbtcv4a4dldzzdz.streamlit.app/

GitHub Repository: https://github.com/Prakritibhandari07/docutrace
Technology Stack
Technology	Purpose
Python	Core application logic
Streamlit	Interactive user interface
ChromaDB	Vector database and semantic retrieval
Chroma default embeddings (all-MiniLM-L6-v2, ONNX)	Text embeddings
Ollama	Local language model inference
PyPDF	PDF text extraction
pytest	Automated testing
OpenRouter	Hosted language model inference

Installation and Setup
Prerequisites
Python 3.11
Git
Ollama
A compatible local language model
1. Clone the repository
```bash
git clone https://github.com/Prakritibhandari07/docutrace.git
cd docutrace
```
2. Create a virtual environment
Windows PowerShell:
```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
```
3. Install dependencies
```powershell
python -m pip install -r requirements-dev.txt
```
4. Start Ollama and download the model
```powershell
ollama pull qwen2.5:3b
```
Ensure Ollama is running before starting the application.
5. Run DocuTrace
```powershell
python -m streamlit run frontend/streamlit_app.py
```
Open the local URL displayed in your terminal, usually:
`http://localhost:8501`
Deploying to Streamlit Community Cloud
Push this repository to GitHub.
On share.streamlit.io, create a new app, select this repository, branch `main`, and set the main file to `frontend/streamlit_app.py`.
Under Advanced settings → Python version, choose 3.11.
Open Settings → Secrets and add the values from `.streamlit/secrets.toml.example`, using your own OpenRouter API key.
Deploy. The first upload downloads the small embedding model, so it can take a minute.
Notes about the hosted demo
Hosted inference uses OpenRouter. Free models have rate limits, so if you see a rate-limit message, wait a moment and try again.
Streamlit Community Cloud storage is temporary. Uploaded PDFs and the index reset when the app restarts, and all visitors share the same document library, so avoid uploading private documents.
To run fully local instead, set `LLM_PROVIDER = "ollama"` and start Ollama as described above.
Application Screenshots
Document Library
![DocuTrace Document Library](screenshots/document-library.png)
Question Answering
![DocuTrace Question Answering](screenshots/question-answering.png)
Supporting Evidence and Citations
![DocuTrace Supporting Evidence](screenshots/supporting-evidence.png)
Demo
![DocuTrace Demo](screenshots/DocuTrace_demo.gif)
Architecture
DocuTrace is a Streamlit-based document intelligence and retrieval-augmented generation (RAG) application. It supports PDF ingestion, evidence-grounded question answering, cross-document comparison, and document analysis.
```mermaid
flowchart TD
    U["User"] --> UI["Streamlit Frontend"]

    subgraph ING["1. Document Ingestion"]
        UI --> PDF["PDF Upload"]
        PDF --> SAVE["Save PDF to data/"]
        SAVE --> LOAD["document_loader.load_pdf()"]
        LOAD --> CHUNK["chunker.create_chunks()"]
        CHUNK --> DELETE["Remove Existing Indexed Chunks"]
        DELETE --> INDEX["vector_store.build_vector_database()"]
        INDEX --> DB[("ChromaDB Persistent Store")]
        INDEX --> LIB["document_library.add_document()"]
    end

    subgraph QA["2. Evidence-Grounded Question Answering"]
        UI --> Q["User Question"]
        Q --> RET["retriever.retrieve_documents()"]
        DB --> RET
        RET --> RANK["Relevance and Evidence Filtering"]
        RANK --> CONTEXT["Adjacent-Page Context and Evidence Assembly"]
        CONTEXT --> LLM["Ollama — Qwen 2.5 3B"]
        LLM --> CIT["Deterministic Citation Attachment"]
        CIT --> ANSWER["Answer and Supporting Evidence"]
        ANSWER --> DISPLAY["Display Answer and Cited Evidence"]
        DISPLAY --> VERIFY["evidence_verifier.verify_answer()"]
        VERIFY --> RESULT["Evidence Verification Results"]
    end

    subgraph OTHER["3. Additional Document Features"]
        UI --> DI["Document Intelligence"]
        DI --> ANALYSIS["Keywords, Headings, Page Mapping, Extractive Summary"]

        UI --> COMP["cross_document_comparator.compare_documents()"]
        COMP --> COMPOUT["Cross-Document Comparison Results"]
    end

    classDef storage fill:#e8f0fe,stroke:#4776b4,color:#172b4d
    classDef process fill:#edf6ed,stroke:#548b54,color:#183d18
    classDef model fill:#f5edff,stroke:#8661b0,color:#34204b
    classDef output fill:#fff4df,stroke:#b58a3c,color:#493512

    class DB,LIB storage
    class LOAD,CHUNK,DELETE,INDEX,RET,RANK,CONTEXT,CIT,DI,ANALYSIS,COMP process
    class LLM model
    class ANSWER,DISPLAY,VERIFY,RESULT,COMPOUT output
```

Engineering Decisions
Local LLM inference: Runs Qwen 2.5 3B through Ollama.
Persistent vector storage: Uses ChromaDB to retain indexed document chunks.
Deterministic citation matching: Uses text similarity and keyword overlap to associate answer claims with potentially relevant evidence.
Evidence verification: Separately evaluates whether cited document passages support the corresponding answer claims.
Context-aware retrieval: Retrieves adjacent-page context to help resolve references spanning PDF pages.
Main components
Frontend: Streamlit interface for uploading documents, asking questions, viewing evidence, and accessing analysis features.
Ingestion: Extracts PDF pages, creates chunks, and stores indexed content in persistent ChromaDB storage.
Retrieval: Finds relevant document passages and filters evidence before answer generation.
Answer generation: Uses Ollama with Qwen 2.5 3B to generate answers from retrieved context.
Citation handling: Attaches citations through deterministic text-similarity and keyword-overlap matching.
Evidence verification: Checks the generated answer against retrieved evidence.
Additional features: Provides document intelligence analysis and cross-document comparison.
Running Tests
Run the automated test suite from the project root:
```powershell
python -m pytest app -q
```
The current test suite has 75 passing tests and 2 skipped tests.
Design Goals
DocuTrace focuses on making document question answering more transparent and inspectable.
Rather than presenting only a generated response, it provides supporting passages and citations so users can examine the source material behind an answer.
Future Improvements
Support for scanned PDFs through OCR.
Improved retrieval and ranking strategies.
More robust evaluation of generated answers.
Expanded document formats.
Deployment and accessibility improvements.
Author
Prakriti Bhandari
GitHub: Prakritibhandari07
LinkedIn: Prakriti Bhandari
