import os
import re
import uuid
import io
import concurrent.futures
from datetime import datetime, timezone
from threading import Lock
from functools import wraps
from typing import List, Dict, Tuple, Iterator, Iterable, Literal

import requests
import fitz  # PyMuPDF
import pytesseract
from PIL import Image
from flask import Flask, request, jsonify
from flask_cors import CORS
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# LangChain imports
from langchain_openai import OpenAIEmbeddings
from langchain_openrouter import ChatOpenRouter
from langchain_core.documents import Document as LCDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda, ConfigurableFieldSpec
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, Filter, FieldCondition, MatchValue, MatchAny, FilterSelector

# Load environment variables
load_dotenv()

app = Flask(__name__)
CORS(app)  # Public access

# Configuration
POCKETBASE_URL = os.getenv("POCKETBASE_URL", "").rstrip("/")
POCKETBASE_TOKEN = os.getenv("POCKETBASE_SUPERUSER_TOKEN")
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
QDRANT_COLLECTION_NAME = os.getenv("QDRANT_COLLECTION_NAME", "legal_docs")
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

# OCR Settings
LANG = "eng+hin"
DPI = 300
OEM = 3
PSM = 3
MAX_WORKERS = 3
NATIVE_TEXT_MIN_CHARS = 50

# Global stores
ocr_executor = concurrent.futures.ThreadPoolExecutor(max_workers=MAX_WORKERS)
ocr_job_statuses = {}
status_lock = Lock()
chat_store: Dict[str, BaseChatMessageHistory] = {}
MESSAGES_TO_KEEP = 10

# Initialize Qdrant
qdrant_client = QdrantClient(url=QDRANT_URL)
try:
    qdrant_client.get_collection(QDRANT_COLLECTION_NAME)
except Exception:
    qdrant_client.create_collection(
        collection_name=QDRANT_COLLECTION_NAME,
        vectors_config=VectorParams(size=1536, distance=Distance.COSINE),
    )

# Initialize LangChain components
embeddings = OpenAIEmbeddings(
    model="openai/text-embedding-3-small",
    openai_api_key=OPENROUTER_API_KEY,
    openai_api_base="https://openrouter.ai/api/v1",
)
vectorstore = QdrantVectorStore(
    client=qdrant_client,
    collection_name=QDRANT_COLLECTION_NAME,
    embedding=embeddings,
)
regular_llm = ChatOpenRouter(model="openai/gpt-4o-mini", openai_api_key=OPENROUTER_API_KEY)
extraction_llm = ChatOpenRouter(
    model=os.getenv("EXTRACTION_MODEL", "google/gemini-2.0-flash-lite-001"),
    openai_api_key=OPENROUTER_API_KEY
)

class CitedAnswer(BaseModel):
    """Answer the user question based only on the given sources, and cite the sources used."""
    answer: str = Field(..., description="The answer to the user question, which is based only on the given sources.")
    citations: List[str] = Field(..., description="The list of chunk_ids of the SPECIFIC sources which justify the answer.")

citation_llm = ChatOpenRouter(
    model="openai/gpt-4o-mini",
    openai_api_key=OPENROUTER_API_KEY
).with_structured_output(CitedAnswer)

# --- PocketBase Helpers ---

def get_pb_headers(multipart=False):
    headers = {"Authorization": f"Bearer {POCKETBASE_TOKEN}"}
    if not multipart:
        headers["Content-Type"] = "application/json"
    return headers

def save_message_to_pb(message_json: str, message_type: str, citations: List[dict] = None, question_type: str = None, ai_answered: bool = None):
    url = f"{POCKETBASE_URL}/api/collections/messages/records"
    data = {
        "message_json": message_json,
        "message_type": message_type,
        "citations": citations if citations else [],
        "question_type": question_type,
        "ai_answered": ai_answered
    }
    try:
        resp = requests.post(url, json=data, headers=get_pb_headers())
        resp.raise_for_status()
    except Exception as e:
        print(f"Error saving message to PocketBase: {e}")

# --- OCR & Extraction Logic ---

def ocr_page(page_num: int, pdf_document: "fitz.Document") -> str:
    pix = pdf_document.load_page(page_num).get_pixmap(dpi=DPI)
    img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("L")
    config = f"--oem {OEM} --psm {PSM}"
    text = pytesseract.image_to_string(img, lang=LANG, config=config)
    return f"--- Page {page_num + 1} ---\n{text}\n\n"

def extract_page_text(page_num: int, pdf_document: "fitz.Document") -> str:
    page = pdf_document.load_page(page_num)
    native_text = page.get_text("text")
    alnum_chars = re.findall(r'[A-Za-z0-9ऀ-ॿ]', native_text)
    if len(alnum_chars) >= NATIVE_TEXT_MIN_CHARS:
        return f"--- Page {page_num + 1} ---\n{native_text}\n\n"
    return ocr_page(page_num, pdf_document)

def clean_ocr_text(text: str) -> str:
    text = re.sub(r'[\x00-\x08\x0B\x0C\x0E-\x1F\x7F]', '', text)
    text = text.replace('\r\n', '\n').replace('\r', '\n')
    text = re.sub(r'(?<!-)-\n[ \t]*', '', text)
    text = '\n'.join(line.rstrip() for line in text.split('\n'))
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'[ \t]{2,}', ' ', text)
    return text.strip()

def extract_legal_content_from_ocr(full_text: str) -> str:
    page_sections = re.split(r'---\s*Page\s*\d+\s*---', full_text)
    page_sections = [p.strip() for p in page_sections if p.strip()]
    
    extraction_prompt = ChatPromptTemplate.from_messages([
        ("system", "Extract meaningful legal content from this page. Skip garbage, stamp noise, and blank pages. If no content, reply SKIP."),
        ("human", "{page_text}")
    ])
    chain = extraction_prompt | extraction_llm | StrOutputParser()
    
    meaningful_parts = []
    for page in page_sections:
        try:
            res = chain.invoke({"page_text": page[:4000]}).strip()
            if res.upper() != "SKIP" and len(res) > 20:
                meaningful_parts.append(res)
        except:
            meaningful_parts.append(page)
    return "\n\n".join(meaningful_parts)

# --- Background Worker ---

def ocr_worker(doc_id, file_name, file_bytes):
    with status_lock:
        ocr_job_statuses[doc_id] = {"status": "processing"}
    
    try:
        # OCR Processing
        doc = fitz.open(stream=file_bytes, filetype="pdf")
        parts = [extract_page_text(i, doc) for i in range(doc.page_count)]
        doc.close()
        
        raw_text = clean_ocr_text("".join(parts))
        clean_text = extract_legal_content_from_ocr(raw_text)
        
        # Chunking & Vector Store
        text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
        chunks = text_splitter.split_text(clean_text)
        
        docs_to_add = []
        ids_to_add = []
        for i, chunk in enumerate(chunks):
            chunk_id = f"{doc_id}_{i}"
            point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))
            docs_to_add.append(LCDocument(page_content=chunk, metadata={"doc_id": doc_id, "chunk_id": chunk_id}))
            ids_to_add.append(point_id)
        
        if docs_to_add:
            vectorstore.add_documents(docs_to_add, ids=ids_to_add)
        
        # Update PocketBase
        url = f"{POCKETBASE_URL}/api/collections/documents/records/{doc_id}"
        update_data = {
            "status": "completed",
            "summarized_case_info": clean_text
        }
        files = {"ocr_file": (file_name, io.BytesIO(file_bytes), "application/pdf")}
        requests.patch(url, data=update_data, files=files, headers=get_pb_headers(multipart=True))
        
        with status_lock:
            ocr_job_statuses[doc_id]["status"] = "completed"
    except Exception as e:
        print(f"OCR Error for {doc_id}: {e}")
        requests.patch(f"{POCKETBASE_URL}/api/collections/documents/records/{doc_id}", 
                       json={"status": "failed"}, headers=get_pb_headers())
        with status_lock:
            ocr_job_statuses[doc_id]["status"] = "failed"

# --- Endpoints ---

@app.route("/ocr", methods=["POST"])
def ocr_endpoint():
    file = request.files.get("file")
    name = request.form.get("name", "document.pdf")
    if not file:
        return jsonify({"error": "No file"}), 400
    
    file_bytes = file.read()
    
    # Create PB record
    resp = requests.post(f"{POCKETBASE_URL}/api/collections/documents/records", 
                         json={"name": name, "status": "processing"}, headers=get_pb_headers())
    doc_id = resp.json()["id"]
    
    ocr_executor.submit(ocr_worker, doc_id, name, file_bytes)
    return jsonify({"id": doc_id, "status": "queued"}), 202

# --- Chat Logic ---

class PruningChatMessageHistory(BaseChatMessageHistory):
    def __init__(self, underlying):
        self.underlying = underlying
    @property
    def messages(self): return self.underlying.messages
    def add_messages(self, messages):
        self.underlying.add_messages(messages)
        if len(self.underlying.messages) > MESSAGES_TO_KEEP:
            self.underlying.messages = self.underlying.messages[-MESSAGES_TO_KEEP:]
    def clear(self): self.underlying.clear()

def get_history(session_id):
    if session_id not in chat_store:
        chat_store[session_id] = ChatMessageHistory()
    return PruningChatMessageHistory(chat_store[session_id])

contextualize_prompt = ChatPromptTemplate.from_messages([
    ("system", "Rewrite the question to be standalone using the history."),
    MessagesPlaceholder("history"),
    ("human", "{input}")
])

citation_prompt = ChatPromptTemplate.from_messages([
    ("system", "Answer strictly using the sources. Cite chunk_ids. If unknown, say so."),
    MessagesPlaceholder("history"),
    ("human", "Question: {input}\n\nSources:\n{context}")
])

def format_docs(docs):
    return "\n\n".join(f"Source chunk_id: {d.metadata['chunk_id']}\nContent: {d.page_content}" for d in docs)

@app.route("/chat", methods=["POST"])
def chat_endpoint():
    data = request.get_json()
    question = data.get("question")
    session_id = data.get("session_id", "default")
    
    # Retrieval
    docs = vectorstore.similarity_search(question, k=4)
    context = format_docs(docs)
    
    # History
    history = get_history(session_id)
    
    # RAG Chain
    chain = citation_prompt | citation_llm
    result = chain.invoke({"input": question, "context": context, "history": history.messages})
    
    # Save to PB
    save_message_to_pb(question, "human", question_type="knowledge_query")
    
    # Fetch chunk info for citations
    cited_chunks = []
    for cid in result.citations:
        # Simple metadata lookup for demo; in real usage, would query Qdrant
        cited_chunks.append({"chunk_id": cid})
    
    save_message_to_pb(result.answer, "ai", citations=cited_chunks, ai_answered=True)
    
    # Update History
    history.add_user_message(question)
    history.add_ai_message(result.answer)
    
    return jsonify({
        "answer": result.answer,
        "citations": cited_chunks,
        "session_id": session_id
    })

if __name__ == "__main__":
    app.run(debug=True, port=5001)
