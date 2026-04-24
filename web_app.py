import os
import fitz
import gradio as gr
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM
import chromadb
import torch
from langchain_text_splitters import CharacterTextSplitter

# ----------------------------
# 1. Global State & Lazy Loading
# ----------------------------
embedder = None
llm_model = None
tokenizer = None
chroma_client = None
collection = None

def get_db():
    global chroma_client, collection
    if chroma_client is None:
        chroma_client = chromadb.PersistentClient(path="./chroma_db")
        collection = chroma_client.get_or_create_collection(name="rag_collection")
    return collection

def get_embedder():
    global embedder
    if embedder is None:
        print("⏳ Loading embedding model...")
        embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return embedder

def get_llm():
    global llm_model, tokenizer
    if llm_model is None:
        print("⏳ Loading TinyLlama model...")
        model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        llm_model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
            device_map="cpu",
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        llm_model.config.use_cache = False
    return llm_model, tokenizer

# ----------------------------
# 2. Logic Functions
# ----------------------------
def chunk_text(text: str, chunk_size=1500, chunk_overlap=200):
    splitter = CharacterTextSplitter(
        separator="\n",
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )
    return splitter.split_text(text)

def process_pdfs(file_paths, keep_existing):
    col = get_db()
    if not keep_existing:
        col.delete(where={"source": {"$ne": "non_existent"}}) # Clear all
        
    if not file_paths:
        return "No files provided.", get_stats()
        
    total_chunks = 0
    emb = get_embedder()
    
    for path in file_paths:
        try:
            doc = fitz.open(path)
            text = ""
            for page in doc:
                text += page.get_text("text") + "\n"
            doc.close()
            
            if not text.strip():
                continue
                
            chunks = chunk_text(text)
            if not chunks:
                continue
                
            # Embed in batches
            embeddings = emb.encode(chunks, batch_size=32).tolist()
            
            ids = [f"{os.path.basename(path)}_chunk_{i}" for i in range(len(chunks))]
            metadatas = [{"source": os.path.basename(path)} for _ in chunks]
            
            col.add(
                documents=chunks,
                embeddings=embeddings,
                metadatas=metadatas,
                ids=ids
            )
            total_chunks += len(chunks)
        except Exception as e:
            print(f"Error processing {path}: {e}")
            
    return f"Successfully indexed {len(file_paths)} files ({total_chunks} chunks).", get_stats()

def get_stats():
    try:
        col = get_db()
        count = col.count()
        return f"**Database Status:** {count} chunks stored."
    except Exception:
        return "**Database Status:** 0 chunks stored."

def clear_db():
    col = get_db()
    col.delete(where={"source": {"$ne": "non_existent"}})
    return "Database cleared successfully.", get_stats()

def ask_question(query, history):
    if not query.strip():
        return history, ""
        
    # Build history
    if history is None:
        history = []
        
    history.append({"role": "user", "content": query})
    yield history, ""
    
    # Retrieve
    col = get_db()
    if col.count() == 0:
        history.append({"role": "assistant", "content": "The database is empty. Please upload some PDFs first!"})
        yield history, ""
        return
        
    emb = get_embedder()
    query_emb = emb.encode([query]).tolist()
    
    results = col.query(
        query_embeddings=query_emb,
        n_results=3
    )
    
    context = ""
    sources = set()
    if results['documents'] and results['documents'][0]:
        for doc, meta in zip(results['documents'][0], results['metadatas'][0]):
            context += doc + "\n\n"
            if meta and 'source' in meta:
                sources.add(meta['source'])
                
    if not context:
        history.append({"role": "assistant", "content": "I couldn't find any relevant information in the documents."})
        yield history, ""
        return
        
    # Generate
    prompt = f"""<|system|>
You are a helpful teaching assistant. Answer the user's question based ONLY on the context below. If the context does not contain the answer, say "I don't know based on the provided documents."
Context:
{context}</s>
<|user|>
{query}</s>
<|assistant|>
"""
    model, tok = get_llm()
    inputs = tok(prompt, return_tensors="pt")
    
    # We yield a loading message
    history.append({"role": "assistant", "content": "Generating answer..."})
    yield history, ""
    
    outputs = model.generate(
        **inputs,
        max_new_tokens=150,
        temperature=0.7,
        do_sample=True,
        pad_token_id=tok.eos_token_id,
    )
    
    response = tok.decode(outputs[0], skip_special_tokens=True)
    answer = response.split("<|assistant|>")[-1].strip()
    
    source_str = "\n\n*Sources: " + ", ".join(sources) + "*" if sources else ""
    final_answer = answer + source_str
    
    history[-1]["content"] = final_answer
    yield history, ""

# ----------------------------
# 3. UI - Built cleanly with Gradio
# ----------------------------
theme = gr.themes.Soft(
    primary_hue="indigo",
    secondary_hue="blue",
    neutral_hue="slate",
    font=[gr.themes.GoogleFont("Inter"), "sans-serif"]
)

with gr.Blocks(title="AI Teaching Assistant", theme=theme) as demo:
    gr.Markdown("# 📚 AI Teaching Assistant\\nUpload your course PDFs and ask questions about them.")
    
    with gr.Row():
        with gr.Column(scale=1):
            gr.Markdown("### 1. Manage Documents")
            files = gr.File(label="Upload PDFs", file_types=[".pdf"], file_count="multiple")
            keep = gr.Checkbox(label="Keep existing documents", value=True)
            
            with gr.Row():
                index_btn = gr.Button("Index Documents", variant="primary")
                clear_btn = gr.Button("Clear Database", variant="secondary")
                
            status_out = gr.Textbox(label="Status", interactive=False)
            stats_out = gr.Markdown(get_stats())
            
        with gr.Column(scale=2):
            gr.Markdown("### 2. Chat with your Documents")
            chatbot = gr.Chatbot(label="Conversation", height=500)
            
            with gr.Row():
                msg = gr.Textbox(show_label=False, placeholder="Type your question and press Enter...", scale=4)
                submit = gr.Button("Ask", variant="primary", scale=1)
                
    # Wiring
    index_btn.click(process_pdfs, inputs=[files, keep], outputs=[status_out, stats_out])
    clear_btn.click(clear_db, outputs=[status_out, stats_out])
    
    submit.click(ask_question, inputs=[msg, chatbot], outputs=[chatbot, msg])
    msg.submit(ask_question, inputs=[msg, chatbot], outputs=[chatbot, msg])

if __name__ == "__main__":
    demo.launch(share=True, server_name="0.0.0.0", server_port=7860)