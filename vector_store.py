# vector_store.py
import chromadb
from sentence_transformers import SentenceTransformer

client = chromadb.PersistentClient(path="vectordb")
collection = client.get_or_create_collection(name="resume_chunks")

def get_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

def clear_collection():
    try:
        existing = collection.get()
        ids = existing.get("ids", [])
        if ids:
            collection.delete(ids=ids)
    except:
        pass

def store_resume_chunks(chunks):
    model = get_model()
    clear_collection()

    for i, chunk in enumerate(chunks):
        embedding = model.encode(chunk).tolist()
        collection.add(
            ids=[f"chunk_{i}"],
            embeddings=[embedding],
            documents=[chunk],
            metadatas=[{"chunk_id": i}]
        )

def get_all_chunks():
    """Get all stored chunks for hybrid retrieval"""
    try:
        results = collection.get()
        return results["documents"]
    except:
        return []

def retrieve_relevant_chunks(job_description, top_k=3):
    """Basic semantic retrieval (kept for backward compatibility)"""
    model = get_model()
    query_embedding = model.encode(job_description).tolist()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )
    return results["documents"][0]