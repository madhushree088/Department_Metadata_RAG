
import os
import uuid
import gradio as gr  # type: ignore[import-not-found]
import chromadb  # type: ignore[import-not-found]
import ollama

from fastapi import FastAPI, HTTPException  # type: ignore[import-not-found]
from pydantic import BaseModel
from pypdf import PdfReader  # type: ignore[import-not-found]
from langchain_text_splitters import RecursiveCharacterTextSplitter # type: ignore[import-not-found]



from contextlib import asynccontextmanager

os.makedirs("uploads", exist_ok=True)

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_or_create_collection(
    name="department_documents"
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=800,
    chunk_overlap=100
)

embedding_model = "nomic-embed-text"
llm_model = "llama3.2"


def get_embedding(text):
    response = ollama.embeddings(
        model=embedding_model,
        prompt=text
    )
    return response["embedding"]


def upload_pdfs(files, department):

    if not files:
        return "Please upload PDF files."

    if not department:
        return "Please select a department."

    departments = ["HR", "Finance", "Marketing", "Technical"]

    if department not in departments:
        return "Invalid department."

    total_chunks = 0

    for file in files:

        filename = os.path.basename(file.name)

        reader = PdfReader(file.name)

        for page_number, page in enumerate(reader.pages, start=1):

            text = page.extract_text() or ""

            if not text.strip():
                continue

            chunks = splitter.split_text(text)

            for chunk in chunks:

                embedding = get_embedding(chunk)

                collection.add(
                    ids=[str(uuid.uuid4())],
                    documents=[chunk],
                    embeddings=[embedding],
                    metadatas=[{
                        "department": department,
                        "filename": filename,
                        "page_number": page_number
                    }]
                )

                total_chunks += 1

    return (
        f"Upload successful!\n"
        f"Department: {department}\n"
        f"Total chunks stored: {total_chunks}"
    )


class SearchRequest(BaseModel):
    question: str
    department: str


def department_search(question, department):

    allowed_departments = [
        "HR", "Finance", "Marketing", "Technical"
    ]

    if department not in allowed_departments:
        raise HTTPException(
            status_code=400,
            detail="Invalid department"
        )

    query_embedding = get_embedding(question)

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=5,
        where={"department": department}
    )

    documents = results["documents"][0]

    if not documents:
        return {
            "department": department,
            "answer": "No relevant documents found.",
            "sources": []
        }

    context = "\n\n".join(documents)

    prompt = f"""
    You are an organizational document assistant.

    Answer the question using ONLY the provided context.

    If the answer is not present in the context,
    say "Information not found in the documents."

    Department: {department}

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    response = ollama.generate(
        model=llm_model,
        prompt=prompt
    )

    sources = []

    for metadata in results["metadatas"][0]:
        sources.append({
            "department": metadata["department"],
            "filename": metadata["filename"],
            "page_number": metadata["page_number"]
        })

    return {
        "department": department,
        "question": question,
        "answer": response["response"],
        "sources": sources
    }


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(lifespan=lifespan)


@app.post("/upload")
def upload_api():
    return {
        "message": "Use the Gradio interface to upload PDFs."
    }


@app.post("/department-search")
def search_api(request: SearchRequest):

    return department_search(
        request.question,
        request.department
    )


with gr.Blocks() as demo:

    gr.Markdown("# Department-Based RAG System")

    gr.Markdown(
        "Upload departmental PDFs into ChromaDB."
    )

    files = gr.File(
        label="Upload PDF files",
        file_count="multiple",
        file_types=[".pdf"]
    )

    department = gr.Dropdown(
        choices=["HR", "Finance", "Marketing", "Technical"],
        label="Select Department"
    )

    upload_button = gr.Button("Upload Documents")

    output = gr.Textbox(
        label="Upload Status",
        lines=5
    )

    upload_button.click(
        upload_pdfs,
        inputs=[files, department],
        outputs=output
    )


app = gr.mount_gradio_app(
    app,
    demo,
    path="/gradio"
)
