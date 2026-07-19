import os
import asyncio
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

# Pinecone & Sparse Vector Utilities
from pinecone import Pinecone
from pinecone_text.sparse import BM25Encoder

# LangChain Imports
from langchain_pinecone import PineconeEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.retrievers import PineconeHybridSearchRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
# =====================================================================
# 1. ENVIRONMENT CONFIGURATION
# =====================================================================
# Replace or ensure these environment variables are set in your OS/IDE

from dotenv import load_dotenv

# Load variables from .env file into the system environment
load_dotenv()


PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY")
INDEX_NAME = "portfolio-hybrid" # Ensure this matches your index exact string name

if not PINECONE_API_KEY or PINECONE_API_KEY.startswith("your-"):
    print("\n[WARNING]: PINECONE_API_KEY contains an empty or default string value!\n")

# =====================================================================
# 2. FASTAPI SYSTEM INITIALIZATION
# =====================================================================
app = FastAPI(title="Pranav Verma AI Portfolio Agent Backend")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =====================================================================
# 3. HYBRID RETRIEVAL CORE CONFIGURATION (Using Pinecone Embeddings)
# =====================================================================
# Connect to native Pinecone client
pc = Pinecone(api_key=PINECONE_API_KEY)
pinecone_index = pc.Index(INDEX_NAME)

# Dense Embeddings via Native Pinecone Model
embeddings = PineconeEmbeddings(model="multilingual-e5-large")

# Initialize default sparse token encoder for BM25 keyword matching
bm25_encoder = BM25Encoder().default()

# Hybrid Retriever assembly (combining dense PineconeEmbeddings and sparse BM25)
retriever = PineconeHybridSearchRetriever(
    embeddings=embeddings,
    sparse_encoder=bm25_encoder,
    index=pinecone_index,
    top_k=6,
    alpha=0.5,
    text_key="text"  # If it returns empty string tokens, toggle this string to "context" or "page_content"
)

# =====================================================================
# 4. STRUCTURAL SYSTEM PROMPTS & LCEL CHAINS
# =====================================================================
def format_docs_with_metadata(docs):
    formatted_chunks = []
    for idx, doc in enumerate(docs):
        source = doc.metadata.get("source", f"Portfolio Data Block {idx+1}")
        content = doc.page_content.strip()
        if content:
            formatted_chunks.append(f"[{source}]:\n{content}")
    return "\n\n---\n\n".join(formatted_chunks)

system_prompt = (
    "You are an advanced AI Portfolio Agent representing Pranav Verma.\n"
    "Your objective is to answer questions about Pranav's professional background using the structural context blocks below.\n\n"
    "Strict Execution Rules:\n"
    "1. If the user asks specifically for 'experiences', 'work history', 'jobs', or 'roles', prioritize extracting company names, "
    "   job titles, dates, and explicit tasks performed at organizations (e.g., Router Protocol, Cubane, ConnectVerse, DevRel roles).\n"
    "2. Crucial: Do not substitute a raw list of technical software tools or skills if the user specifically requests chronological career experience.\n"
    "3. Keep the presentation elegant and professional. Format outputs with bold headers for companies/projects, followed by bulleted items.\n"
    "4. If the provided context genuinely contains zero cross-references to the query, politely clarify that the database slice returned "
    "   peripheral skills instead of historical records, and mention what areas you are capable of expanding upon based on the current context.\n\n"
    "Context Blocks:\n{context}. Just answer what is needed , dont say anything extra"
)

prompt_template = ChatPromptTemplate.from_messages([
    ("system", system_prompt),
    ("human", "{question}")
])

llm = ChatGoogleGenerativeAI(model="gemini-3.1-flash-lite", temperature=0.1)

rag_chain = (
    {
        "context": retriever | format_docs_with_metadata,
        "question": RunnablePassthrough()
    }
    | prompt_template
    | llm
    | StrOutputParser()
)

# =====================================================================
# 5. DATA TUNNELS & REQUEST ROUTING
# =====================================================================
class ChatQuery(BaseModel):
    question: str

@app.post("/chat/")
async def chat_endpoint(payload: ChatQuery):
    if not payload.question.strip():
        raise HTTPException(status_code=400, detail="Query prompt cannot be blank.")

    async def token_generator():
        try:
            async for chunk in rag_chain.astream(payload.question):
                if chunk:
                    yield str(chunk)
                await asyncio.sleep(0.01)
        except Exception as e:
            yield f"\n[Backend Error Execution Hook Triggered: {str(e)}]"

    return StreamingResponse(token_generator(), media_type="text/plain")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)