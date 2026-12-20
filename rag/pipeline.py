from .loading import load_documents
from .parsing import parse_and_preprocess
from .chunking import chunk_documents
from .indexing import build_index,load_index
from .retrieval import retrieve
from .generation import generate_answer
from . import config
from .augmentation import detect_question_language

def ingest():
    pages=parse_and_preprocess(load_documents()); chunks=chunk_documents(pages); index=build_index(chunks); return pages,chunks,index

def answer_question(question,index=None,hybrid=False,rerank=False):
    if not (question or '').strip(): return '',[],[]
    index=index or load_index(); hits=retrieve(question,index,hybrid=hybrid,rerank=rerank)
    language=detect_question_language(question)
    refusal='Le corpus ne contient pas assez d’information pour répondre.' if language=='fr' else 'The corpus does not contain enough information to answer.'
    best_score=max((h.get('dense_score',h.get('score',0)) for h in hits),default=0.0)
    if not hits or best_score<config.REFUSAL_THRESHOLD: return refusal,[],hits
    answer,sources=generate_answer(question,hits)
    if answer=='INSUFFICIENT_CONTEXT': return refusal,[],hits
    return answer,sources,hits
