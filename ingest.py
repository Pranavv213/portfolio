import os
from pinecone import Pinecone, ServerlessSpec
from pinecone_text.sparse import BM25Encoder
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_pinecone import PineconeEmbeddings
from langchain_community.retrievers import PineconeHybridSearchRetriever

# =====================================================================
# 1. DEFINE STRATEGIC ENVIRONMENT & CONFIGURATIONS
# =====================================================================
os.environ["PINECONE_API_KEY"] = "" 

# Defining target identities for the brand-new hybrid index structure
NEW_INDEX_NAME = "portfolio-hybrid"
PDF_PATH = "portfolio.pdf" # Provide the local file path to your PDF document

# ---------------------------------------------------------------------
# 2. CREATE THE HYBRID SEARCH PINE CONE INDEX
# ---------------------------------------------------------------------
print("Initializing connection to Pinecone Native Client...")
pc = Pinecone(api_key=os.environ["PINECONE_API_KEY"])

# Check if index already exists to avoid duplication errors
if NEW_INDEX_NAME not in pc.list_indexes().names():
    print(f"Index '{NEW_INDEX_NAME}' not found. Spawning new instance layout...")
    pc.create_index(
        name=NEW_INDEX_NAME,
        dimension=1024,        # 1024 matches the 'multilingual-e5-large' output distribution vector shape
        metric="dotproduct",   # REQUIRED BY PINECONE: crucial metric setting required for sparse value storage
        spec=ServerlessSpec(
            cloud="aws",
            region="us-east-1"  # Replace with your target cloud zone region configuration if different
        )
    )
    print("New Serverless dotproduct index built successfully.")
else:
    print(f"Index '{NEW_INDEX_NAME}' already exists. Skipping resource generation.")

pinecone_index = pc.Index(NEW_INDEX_NAME)

# ---------------------------------------------------------------------
# 3. EXTRACTION AND STRUCTURAL SPLITTING
# ---------------------------------------------------------------------
print(f"Reading target file contents from: {PDF_PATH}...")
if not os.path.exists(PDF_PATH):
    raise FileNotFoundError(f"Missing file path validation: '{PDF_PATH}'. Please verify placement path coordinates.")

loader = PyPDFLoader(PDF_PATH)
raw_documents = loader.load()

# Split the document text up systematically to keep concepts clean
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap=100
)
split_docs = text_splitter.split_documents(raw_documents)
print(f"Successfully processed and generated {len(split_docs)} individual text context slices.")

# Extract pure text arrays to train the sparse dictionary map
corpus = [doc.page_content for doc in split_docs]

# ---------------------------------------------------------------------
# 4. ENCODING GENERATION & COMPILATION
# ---------------------------------------------------------------------
print("Initializing Embedding Framework and Sparse Dictionary Models...")
# Initialize dense embedding space models matching the index dimension metrics
embeddings = PineconeEmbeddings(model="multilingual-e5-large")

# Setup the hybrid sparse engine tokenizer using the default token distribution settings
bm25_encoder = BM25Encoder().default()
# Crucial: Fit the BM25 model to your specific text text so it recognizes exact terms
bm25_encoder.fit(corpus)

# Construct the loading retriever pipeline configuration mappings
retriever = PineconeHybridSearchRetriever(
    embeddings=embeddings,
    sparse_encoder=bm25_encoder,
    index=pinecone_index,
    text_key="text"  # Maps metadata text key directly
)

# ---------------------------------------------------------------------
# 5. EXECUTE UPSERT DATA TUNNEL
# ---------------------------------------------------------------------
print(f"Upserting vectors into Pinecone index '{NEW_INDEX_NAME}'...")

# Feed the mapped textual lists and pass metadata references downstream
texts = [doc.page_content for doc in split_docs]
metadatas = [
    {
        "source": doc.metadata.get("source", PDF_PATH),
        "page": doc.metadata.get("page", 0)
    } 
    for doc in split_docs
]

# Write to the index
retriever.add_texts(texts=texts, metadatas=metadatas)

print("\nIngestion pipeline complete. The hybrid index is populated and ready.")