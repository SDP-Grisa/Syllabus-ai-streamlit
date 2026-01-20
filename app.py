import streamlit as st
import os, io, math, re, shutil
from io import BytesIO
from typing import List

# ----------- CORE LIBS -----------
import PyPDF2
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer
import requests

# ----------- OCR & IMAGE -----------
from PIL import Image, ImageEnhance
import pytesseract
from pdf2image import convert_from_bytes
import fitz  # PyMuPDF
import imagehash

# ================= STREAMLIT CONFIG =================
st.set_page_config(
    page_title="📚 RAG Syllabus Assistant",
    page_icon="📚",
    layout="wide"
)

st.title("📚 RAG Syllabus Assistant")
st.caption("Upload a syllabus PDF and ask intelligent questions using RAG + OCR")

# ================= SECRETS =================
HF_TOKEN = st.secrets["HF_TOKEN"]

HF_API_URL = "https://router.huggingface.co/v1/chat/completions"
MODEL_NAME = "meta-llama/Llama-3.1-8B-Instruct:fastest"

HEADERS = {
    "Authorization": f"Bearer {HF_TOKEN}",
    "Content-Type": "application/json"
}

# ================= CACHE MODELS =================
@st.cache_resource
def load_models():
    embed = SentenceTransformer("all-MiniLM-L6-v2")
    client = chromadb.Client(
        Settings(
            persist_directory="./chroma_db",
            anonymized_telemetry=False
        )
    )
    return embed, client

embedding_model, chroma_client = load_models()

# ================= CONSTANTS =================
OCR_THRESHOLD = 50
IMAGE_DIR = "data/images"
os.makedirs(IMAGE_DIR, exist_ok=True)

# ================= PDF TEXT EXTRACTION =================
def extract_text_from_pdf(pdf_bytes: bytes):
    reader = PyPDF2.PdfReader(io.BytesIO(pdf_bytes))
    pages = []

    try:
        images = convert_from_bytes(pdf_bytes, dpi=200)
    except:
        images = []

    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        text = text.strip()

        if len(text) < OCR_THRESHOLD and images:
            img = images[i].convert("L")
            ocr_text = pytesseract.image_to_string(img)
            if len(ocr_text.strip()) > len(text):
                text = ocr_text.strip()

        if text:
            pages.append({"page": i + 1, "text": text})

    return pages

# ================= IMAGE UTILITIES =================
def image_entropy(img: Image.Image) -> float:
    hist = img.histogram()
    total = sum(hist)
    entropy = 0
    for c in hist:
        if c == 0:
            continue
        p = c / total
        entropy -= p * math.log2(p)
    return entropy

def extract_images_from_pdf(pdf_bytes: bytes):
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")

    seen_hashes = []
    image_data = []

    for page_index in range(len(doc)):
        page = doc[page_index]
        images = page.get_images(full=True)

        for img in images:
            base = doc.extract_image(img[0])
            img_bytes = base["image"]
            ext = base["ext"]

            pil = Image.open(BytesIO(img_bytes)).convert("RGB")

            if image_entropy(pil) < 4.0:
                continue

            h = imagehash.phash(pil)
            if any(abs(h - sh) <= 5 for sh in seen_hashes):
                continue

            seen_hashes.append(h)

            path = os.path.join(
                IMAGE_DIR, f"page{page_index+1}_{len(seen_hashes)}.{ext}"
            )
            with open(path, "wb") as f:
                f.write(img_bytes)

            image_data.append({
                "page": page_index + 1,
                "path": path
            })

    doc.close()
    return image_data

def ocr_image_text(path: str):
    try:
        img = Image.open(path).convert("L")
        img = ImageEnhance.Contrast(img).enhance(2.0)
        text = pytesseract.image_to_string(img, config="--psm 6")
        return re.sub(r"[^a-zA-Z0-9\s\.,:-]", "", text).strip()
    except:
        return ""

# ================= CHUNKING =================
def chunk_pages(pages, chunk_size=500, overlap=100):
    chunks = []
    for p in pages:
        words = p["text"].split()
        for i in range(0, len(words), chunk_size - overlap):
            chunk = " ".join(words[i:i + chunk_size])
            if chunk.strip():
                chunks.append({"page": p["page"], "text": chunk})
    return chunks

# ================= LLM QUERY =================
def llm_query(question, chunks):
    if not chunks:
        return "Answer not found in the document."

    context = "\n".join(
        f"Page {c['page']}: {c['text']}" for c in chunks[:15]
    )

    prompt = f"""
Answer strictly using the PDF content.
If answer not present, say:
"Answer not found in the document."

PDF CONTENT:
{context}

QUESTION:
{question}
"""

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": "Answer strictly from PDF."},
            {"role": "user", "content": prompt}
        ],
        "temperature": 0.1,
        "max_tokens": 350
    }

    r = requests.post(HF_API_URL, headers=HEADERS, json=payload)
    if r.status_code != 200:
        return "Answer not found in the document."

    return r.json()["choices"][0]["message"]["content"].strip()

# ================= SESSION STATE =================
if "ready" not in st.session_state:
    st.session_state.ready = False

# ================= UI =================
st.header("📤 Upload PDF")

uploaded = st.file_uploader("Upload syllabus PDF", type=["pdf"])

if uploaded and st.button("🚀 Process PDF"):
    with st.spinner("Processing PDF..."):
        pdf_bytes = uploaded.read()

        pages = extract_text_from_pdf(pdf_bytes)

        images = extract_images_from_pdf(pdf_bytes)
        for img in images:
            text = ocr_image_text(img["path"])
            if text:
                pages.append({
                    "page": img["page"],
                    "text": f"[Image OCR] {text}"
                })

        chunks = chunk_pages(pages)
        texts = [c["text"] for c in chunks]
        embeddings = embedding_model.encode(texts).tolist()

        try:
            chroma_client.delete_collection("syllabus")
        except:
            pass

        col = chroma_client.create_collection("syllabus")
        col.add(
            documents=texts,
            embeddings=embeddings,
            metadatas=[{"page": c["page"]} for c in chunks],
            ids=[f"c{i}" for i in range(len(texts))]
        )

        st.session_state.ready = True
        st.success(f"PDF processed. Chunks: {len(texts)}")

# ================= QUERY =================
if st.session_state.ready:
    st.divider()
    st.header("💬 Ask Question")

    q = st.text_input("Enter your question")

    if st.button("🔍 Ask") and q:
        with st.spinner("Thinking..."):
            col = chroma_client.get_collection("syllabus")
            q_emb = embedding_model.encode([q]).tolist()
            res = col.query(q_emb, n_results=5)

            chunks = [
                {"page": m["page"], "text": d}
                for d, m in zip(res["documents"][0], res["metadatas"][0])
            ]

            ans = llm_query(q, chunks)

            st.subheader("Answer")
            st.write(ans)

# ================= RESET =================
st.divider()
if st.button("🔄 Reset Database"):
    try:
        chroma_client.delete_collection("syllabus")
    except:
        pass
    shutil.rmtree(IMAGE_DIR, ignore_errors=True)
    os.makedirs(IMAGE_DIR, exist_ok=True)
    st.session_state.ready = False
    st.success("Reset complete")
