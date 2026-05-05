from fastapi import APIRouter, UploadFile, File, HTTPException
from src.ingest import add_documents, remove_document, list_documents
import os
import shutil

router = APIRouter()

UPLOAD_DIR = "assets"


@router.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.endswith((".pdf", ".docx")):
        raise HTTPException(
            status_code=400, detail="Only PDF and DOCX files are supported"
        )

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    chunks_added = add_documents(file_path)

    return {
        "status": "success",
        "message": f"{file.filename} uploaded successfully",
        "filename": file.filename,
        "chunks": chunks_added,
    }


@router.delete("/remove/{source_name}")
async def remove_pdf(source_name: str):
    success = remove_document(source_name)
    if not success:
        raise HTTPException(
            status_code=404, detail=f"Document '{source_name}' not found"
        )
    return {
        "status": "success",
        "message": f"{source_name} removed successfully",
        "filename": source_name,
    }


@router.get("/list")
async def list_pdfs():
    docs = list_documents()
    return {
        "status": "success",
        "documents": docs,
        "count": len(docs),
    }


@router.get("/chunks")
async def get_chunks(limit: int = 100, offset: int = 0):
    from src.retriever import get_vectorstore

    vectorstore = get_vectorstore()

    docs = vectorstore.get(include=["documents", "metadatas"])

    all_docs = []
    for i, (doc_id, text, metadata) in enumerate(
        zip(docs.get("ids", []), docs.get("documents", []), docs.get("metadatas", []))
    ):
        all_docs.append(
            {
                "id": doc_id,
                "text": text[:500] + "..." if len(text) > 500 else text,
                "source": metadata.get("source", "unknown") if metadata else "unknown",
                "page": metadata.get("page", "N/A") if metadata else "N/A",
            }
        )

    return {
        "status": "success",
        "chunks": all_docs[offset : offset + limit],
        "total": len(all_docs),
        "showing": len(all_docs[offset : offset + limit]),
    }
