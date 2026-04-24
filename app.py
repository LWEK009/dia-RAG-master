import os
import fitz  # PyMuPDF for PDF reading
from langchain_text_splitters import CharacterTextSplitter
from sentence_transformers import SentenceTransformer
import chromadb
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

# ----------------------------
# 1) PDF extraction
# ----------------------------
def extract_text_from_pdf(pdf_path: str, pages=None) -> str:
    """
    Extract text from a PDF.
    pages: list of page numbers to extract (0-indexed). If None, extract all pages.
    """
    doc = fitz.open(pdf_path)
    text = ""
    if pages is None:
        pages = range(len(doc))
    for i in pages:
        page = doc[i]
        text += page.get_text()
    doc.close()
    return text

# ----------------------------
# 2) Chunking
# ----------------------------
def chunk_text(text: str, chunk_size=800, chunk_overlap=150):
    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    return splitter.split_text(text)

# ----------------------------
# 3) Vector DB
# ----------------------------
def get_chroma_collection():
    client = chromadb.PersistentClient(path="db")
    return client.get_or_create_collection(name="course_materials")

# ----------------------------
# 4) Embeddings
# ----------------------------
embedder = SentenceTransformer("all-MiniLM-L6-v2")

def embed_texts(texts):
    return embedder.encode(texts).tolist()

# ----------------------------
# 5) Index PDF
# ----------------------------
def index_pdf(pdf_path: str, pages=None):
    print(f"\n📄 Reading PDF: {pdf_path}")
    raw_text = extract_text_from_pdf(pdf_path, pages)
    chunks = chunk_text(raw_text)
    print(f"✅ Extracted {len(chunks)} chunks.")

    collection = get_chroma_collection()
    try:
        collection.delete(where={})
    except Exception:
        pass

    embeddings = embed_texts(chunks)
    ids = [f"chunk_{i}" for i in range(len(chunks))]

    collection.add(
        ids=ids,
        documents=chunks,
        embeddings=embeddings
    )
    print("✅ PDF indexed into ChromaDB successfully.\n")

# ----------------------------
# 6) Retrieve context
# ----------------------------
def retrieve_context(query: str, k=4):
    collection = get_chroma_collection()
    query_emb = embed_texts([query])
    results = collection.query(
        query_embeddings=query_emb,
        n_results=k
    )
    return results["documents"][0]

# ----------------------------
# 7) Local LLM using Transformers
# ----------------------------
print("Loading TinyLlama model...")
model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype=torch.float32,
    device_map="cpu",
    low_cpu_mem_usage=True,
    trust_remote_code=True
)
model.config.use_cache = False
print("Model loaded successfully!")

# ----------------------------
# 8) Ask question
# ----------------------------
def ask_rag(query: str):
    context_chunks = retrieve_context(query)
    context_text = "\n\n".join([f"- {c}" for c in context_chunks])

    prompt = f"""<|system|>
You are an AI teaching assistant.
Answer the student's question using ONLY the provided course context.
If the answer is not in the context, say: "I cannot find this in the course material."
</|system|>
<|user|>
Course context:
{context_text}

Student question:
{query}
</|user|>
<|assistant|>
"""
    
    inputs = tokenizer(prompt, return_tensors="pt")
    outputs = model.generate(
        **inputs,
        max_new_tokens=300,
        temperature=0.7,
        do_sample=True,
        pad_token_id=tokenizer.eos_token_id
    )
    
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    # Extract only the assistant's response
    answer = response.split("<|assistant|>")[-1].strip()
    
    return answer, context_chunks

# ----------------------------
# 9) Main
# ----------------------------
if __name__ == "__main__":
    # ----------------------------
    # CONFIG: PDFs and pages to index
    # Example: {'course1.pdf': None} = all pages
    # Example: {'course1.pdf': [0,1,2]} = only first 3 pages
    # ----------------------------
    pdfs_to_index = {
        "data/course.pdf": None  # change file name or pages as needed
    }

    for pdf_file, pages in pdfs_to_index.items():
        if not os.path.exists(pdf_file):
            raise FileNotFoundError(f"❌ PDF not found: {pdf_file}")
        index_pdf(pdf_file, pages)

    print("🎓 RAG Teaching Assistant is ready!")
    print("Type your question (or 'exit'):\n")

    while True:
        q = input("You: ")
        if q.lower() in ["exit", "quit"]:
            print("👋 Bye!")
            break

        answer, sources = ask_rag(q)
        print("\n🤖 Answer:\n", answer)
        print("\n📌 Sources (retrieved chunks):")
        for i, s in enumerate(sources, 1):
            print(f"\n--- Source {i} ---\n{s[:500]}...")
        print("\n" + "=" * 60 + "\n")
