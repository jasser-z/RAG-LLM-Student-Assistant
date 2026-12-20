from sentence_transformers import SentenceTransformer
from .config import EMBED_MODEL
_model=None
def _get_model():
    global _model
    if _model is None: _model=SentenceTransformer(EMBED_MODEL)
    return _model
def embed_texts(texts): return _get_model().encode(['passage: '+x for x in texts],normalize_embeddings=True,show_progress_bar=False).tolist()
def embed_query(query): return _get_model().encode(['query: '+query],normalize_embeddings=True,show_progress_bar=False)[0].tolist()
