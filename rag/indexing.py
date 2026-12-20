import chromadb
from .config import DB
from .embeddings import embed_texts
def build_index(chunks):
    client=chromadb.PersistentClient(path=str(DB)); names=[c.name for c in client.list_collections()]
    if 'rag_corpus' in names: client.delete_collection('rag_corpus')
    col=client.get_or_create_collection('rag_corpus',metadata={'hnsw:space':'cosine'})
    if chunks: col.add(ids=[x['metadata']['chunk_id'] for x in chunks],documents=[x['text'] for x in chunks],metadatas=[x['metadata'] for x in chunks],embeddings=embed_texts([x['text'] for x in chunks]))
    return col
def load_index():
    client=chromadb.PersistentClient(path=str(DB))
    try: return client.get_collection('rag_corpus')
    except Exception: return None
