**Deadline: 7 May 2026**

# Final Project: RAG-Based System

## 1. System Overview
Students must design a RAG-based assistant for a domain of their own choice. The system retrieves relevant passages from a curated knowledge base built around the chosen domain, and generates grounded, cited responses via a large language model. 

Domain selection is open: examples include Law, Finance, Agriculture, Engineering, Education, Culinary Arts, History, and any other field with a body of written documents.  
**The domain you select must remain consistent across all deliverables.** ## 2. Architecture
The three-stage pipeline below is fixed — only the document corpus and embedding model change based on your domain:

| Stage | Description |
| :--- | :--- |
| **1. Document Ingestion** | Domain documents (PDF/DOCX) — chosen by the student — chunked and embedded into a vector store. |
| **2. Semantic Retrieval** | User query is embedded; top-k = 5 most relevant chunks retrieved from the knowledge base. |
| **3. Augmented Generation** | Retrieved chunks injected into LLM prompt; response generated with inline source citations — grounded strictly in retrieved documents. |

## 3. Requirements
All requirements below are mandatory and domain-agnostic. Where a requirement references a domain-specific element (embedding model, disclaimer), the student defines that element and documents the rationale.

| ID | Requirement | Description |
| :--- | :--- | :--- |
| **FR-01** | **NL Query Input** | Accept free-form questions in the student's chosen domain via a chat interface. |
| **FR-02** | **Vector Embedding** | Embed documents and queries using a domain-appropriate embedding model (student's choice, justified in report). |
| **FR-03** | **Semantic Retrieval** | Retrieve top-k = 5 chunks per query; minimum cosine similarity threshold of 0.65. |
| **FR-04** | **Grounded Generation** | LLM must generate responses conditioned only on retrieved context — no hallucination beyond source documents. |
| **FR-05** | **Source Citation** | Every response must cite the source document and page/section number. |
| **FR-06** | **KB Update** | Admins can add or remove documents from the knowledge base without retraining the embedding model. |
| **FR-07** | **Domain Disclaimer** | A domain-appropriate disclaimer (student-defined) appended to every response (e.g., 'This is not professional legal/financial/engineering advice'). |

## 4. Deliverables
* Domain selection rationale & knowledge base curation
* Ingestion pipeline & embedding module
* Retrieval engine & vector store
* LLM integration & prompt engineering
* Frontend UI & API

## 5. Use LangChain + LangGraph Agentic Pipeline
Re-architect your system using LangChain as the RAG orchestration layer and LangGraph to model the pipeline as a stateful, multi-node agentic graph. This replaces the linear retrieval-then-generate flow with a controllable, looping agent that can reflect, re-retrieve, and route dynamically.

| LangChain Component | Role in System | Class / Module |
| :--- | :--- | :--- |
| **Document Loader** | Load domain-specific PDFs and DOCX files chosen by the student | `PyPDFLoader`, `Docx2txtLoader` |
| **Text Splitter** | Chunk documents at 512 tokens with 64-token overlap | `RecursiveCharacterTextSplitter` |
| **Embedding Model** | Embed chunks and queries — student selects a domain-appropriate model and justifies the choice | `HuggingFaceEmbeddings` (model TBD by student) |
| **Vector Store** | Store and retrieve chunk embeddings via ANN search | `FAISS.from_documents()` / `Chroma` |
| **Retriever** | Fetch top-k = 5 relevant chunks per query | `vectorstore.as_retriever(k=5)` |
| **Prompt Template** | Inject retrieved context + user query into LLM prompt | `ChatPromptTemplate.from_messages()` |

## 6. Domain Selection Guidelines
When selecting your domain, consider the following criteria:
* **Document availability:** You must be able to collect at least 10 high-quality PDF/DOCX source documents.
* **Query diversity:** The domain should support a variety of meaningful natural-language questions.
* **Disclaimer relevance:** There should be a clear need for a responsible-use disclaimer in this domain.
* **Embedding model fit:** A general or domain-specific embedding model should be justifiable for your chosen field.
* **Originality:** Avoid replicating the medical domain example; penalty applies for near-identical topics.