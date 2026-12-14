import os
import glob
import time
import streamlit as st
from google import genai
from pypdf import PdfReader
import chromadb

st.set_page_config(page_title="Indian Fintech Policy Copilot", page_icon="🇮🇳", layout="centered")
st.title("🇮🇳 Indian Fintech & Digital Payments Policy Copilot")
st.caption("Grounded RAG Assistant built on 8 official RBI & NPCI guidelines • Powered by Gemini & ChromaDB")

# Load API key from Streamlit Secrets
api_key = st.secrets.get("GEMINI_API_KEY") or os.environ.get("GEMINI_API_KEY")
if not api_key:
    st.error("Missing GEMINI_API_KEY in Streamlit Secrets. Please add it in App Settings -> Secrets.")
    st.stop()

client = genai.Client(api_key=api_key)
EMBEDDING_MODEL = "gemini-embedding-001"
GENERATION_MODEL = "gemini-3.5-flash-lite"

@st.cache_resource(show_spinner="Indexing official RBI & NPCI PDFs into ChromaDB (runs once)...")
def build_vector_db():
    chroma_client = chromadb.PersistentClient(path="./fintech_rag_db")
    collection = chroma_client.get_or_create_collection(name="rbi_npci_policies")
    
    # Only embed if database is empty
    if collection.count() == 0:
        pdf_files = sorted(glob.glob("*.pdf"))
        chunks, metadatas = [], []
        chunk_size, overlap = 600, 80
        
        for pdf_file in pdf_files:
            reader = PdfReader(pdf_file)
            for page_num, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                for i in range(0, len(text), chunk_size - overlap):
                    piece = text[i:i+chunk_size].strip()
                    if len(piece) > 40:
                        chunks.append(piece)
                        metadatas.append({"source": pdf_file, "page": page_num})
        
        # Batched embedding with Free-Tier rate limit protection
        embeddings = []
        batch_size = 80
        idx = 0
        while idx < len(chunks):
            batch = chunks[idx:idx+batch_size]
            try:
                res = client.models.embed_content(model=EMBEDDING_MODEL, contents=batch)
                embeddings.extend([e.values for e in res.embeddings])
                idx += batch_size
                if idx < len(chunks):
                    time.sleep(62)
            except Exception:
                time.sleep(65)
                
        collection.add(
            ids=[f"chunk_{i}" for i in range(len(chunks))],
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas
        )
    return collection

collection = build_vector_db()

# Sidebar with sample questions & architecture info
with st.sidebar:
    st.header("💡 Try Sample Questions")
    sample_qs = [
        "What is my liability if unauthorized money is debited due to a third-party breach?",
        "How many days does a bank have to close my credit card after a request?",
        "What is the maximum limit for a Full-KYC PPI wallet?",
        "What is the maximum compensation the RBI Ombudsman can award?",
        "What is the current RBI repo rate?"
    ]
    for q in sample_qs:
        if st.button(q, use_container_width=True):
            st.session_state["prefill_q"] = q
            
    st.divider()
    st.markdown(f"**Vector DB Status:** `{collection.count()}` chunks indexed across 8 PDFs.")

def ask_copilot(question):
    q_emb = client.models.embed_content(model=EMBEDDING_MODEL, contents=question).embeddings[0].values
    results = collection.query(query_embeddings=[q_emb], n_results=5)
    
    docs = results["documents"][0]
    metas = results["metadatas"][0]
    
    context_blocks = [f"[Source: {m['source']}, Page {m['page']}]\n{d}" for d, m in zip(docs, metas)]
    context_text = "\n\n---\n\n".join(context_blocks)
    
    prompt = f"""You are an Indian Fintech & Digital Payments Policy Copilot built on official RBI and NPCI guidelines.
Answer the user's question using ONLY the retrieved policy excerpts below.
Rules:
1. Cite the exact source inline after each fact using [Source: filename, Page X].
2. Be clear, structured, and concise.
3. If the excerpts do NOT contain the answer, respond strictly with: "I cannot find this information in the uploaded RBI/NPCI policy documents." Do NOT guess.

Retrieved Policy Excerpts:
{context_text}

User Question:
{question}"""

    response = client.models.generate_content(model=GENERATION_MODEL, contents=prompt)
    return response.text

# Chat history state
if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# Handle sidebar click or chat input
user_query = st.chat_input("Ask any question about RBI/NPCI UPI, cards, wallets, or fraud rules...")
if "prefill_q" in st.session_state:
    user_query = st.session_state.pop("prefill_q")

if user_query:
    st.session_state.messages.append({"role": "user", "content": user_query})
    with st.chat_message("user"):
        st.markdown(user_query)
        
    with st.chat_message("assistant"):
        with st.spinner("Searching RBI & NPCI circulars..."):
            reply = ask_copilot(user_query)
            st.markdown(reply)
    st.session_state.messages.append({"role": "assistant", "content": reply})

