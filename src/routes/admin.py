from fastapi import APIRouter, UploadFile, File, HTTPException
from src.ingest import add_documents, remove_document, list_documents
import os
import shutil

router = APIRouter()

UPLOAD_DIR = "assets"


@router.post("/upload")
async def upload_pdf(file: UploadFile = File(...)):
    if not file.filename.endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")

    os.makedirs(UPLOAD_DIR, exist_ok=True)
    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    chunks_added = add_documents(file_path)

    return {"message": f"{file.filename} added", "chunks": chunks_added}


@router.delete("/remove/{source_name}")
async def remove_pdf(source_name: str):
    success = remove_document(source_name)
    if not success:
        raise HTTPException(
            status_code=404, detail=f"Document '{source_name}' not found"
        )
    return {"message": f"{source_name} removed"}


@router.get("/list")
async def list_pdfs():
    docs = list_documents()
    return {"documents": docs}
