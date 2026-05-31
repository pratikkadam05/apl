# Legal RAG Project

An end-to-end Python backend for processing legal PDF documents and providing a RAG-based chat interface, integrated with PocketBase and Qdrant.

## Features

- **OCR Pipeline**: 
    - Hybrid extraction: Native PDF text extraction with Tesseract OCR fallback.
    - AI Cleaning: Uses Gemini 2.0 Flash Lite to filter garbage and extract meaningful legal facts.
    - Automatic Chunking: Splits text and stores it in Qdrant Vector Store.
    - PocketBase Integration: Stores PDF files and metadata directly in PocketBase using a superuser token.
- **RAG Chat API**:
    - Citation-aware: Answers are strictly grounded in provided sources with source citations.
    - Zero Hallucination: Engineered prompts to prevent fabrication of facts.
    - History Management: In-memory session history with PocketBase persistence for messages.
    - Public Access: Endpoints are open for direct use by Flutter or other frontends.

## Prerequisites

- Python 3.10+
- Tesseract OCR installed on the system path.
- Qdrant running locally (default: http://localhost:6333).
- PocketBase running (default: http://127.0.0.1:8090).

## Setup

1. **Clone the repository** (or navigate to the directory).
2. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
3. **Configure Environment Variables**:
   Edit the `.env` file with your keys:
   - `POCKETBASE_URL`: Your PocketBase instance URL.
   - `POCKETBASE_SUPERUSER_TOKEN`: Your superuser token for administrative access.
   - `OPENROUTER_API_KEY`: API key for OpenRouter (GPT-4o-mini and Gemini).
   - `QDRANT_URL`: URL of your Qdrant instance.

## API Documentation

### 1. OCR Endpoint
**URL**: `/ocr`  
**Method**: `POST`  
**Body (form-data)**:
- `file`: The PDF document.
- `name`: (Optional) Name of the document.

**Response**:
```json
{
  "id": "pocketbase_record_id",
  "status": "queued"
}
```

### 2. Chat Endpoint
**URL**: `/chat`  
**Method**: `POST`  
**Body (JSON)**:
```json
{
  "question": "What are the key facts of this case?",
  "session_id": "unique_session_id"
}
```

**Response**:
```json
{
  "answer": "The case involves...",
  "citations": [{"chunk_id": "doc_id_0"}],
  "session_id": "unique_session_id"
}
```

## Database Schema Requirements

Ensure your PocketBase has the following collections:

### `documents`
- `name` (text)
- `status` (text)
- `summarized_case_info` (text, long)
- `ocr_file` (file)

### `messages`
- `message_json` (text)
- `message_type` (select: human, ai)
- `citations` (json)
- `question_type` (select: greeting, casual, knowledge_query)
- `ai_answered` (bool)

## Running the Application

```bash
python app.py
```
The server will start on `http://127.0.0.1:5001`.
