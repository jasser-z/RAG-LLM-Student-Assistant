import re
from functools import lru_cache
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder
from .embeddings import embed_query
from .config import TOP_K,RERANK_MODEL

def _tokens(text):
    return re.findall(r"[a-zà-ÿ0-9]+",(text or '').lower())

@lru_cache(maxsize=1)
def _reranker():
    return CrossEncoder(RERANK_MODEL,device='cpu')

def retrieve(question,index,k=TOP_K,hybrid=False,rerank=False):
    if index is None or index.count()==0: return []
    candidate_k=min(index.count(),max(k*8,20))
    dense=index.query(query_embeddings=[embed_query(question)],n_results=candidate_k,include=['documents','metadatas','distances'])
    dense_rows=[]
    for rank,(doc,meta,dist,doc_id) in enumerate(zip(dense['documents'][0],dense['metadatas'][0],dense['distances'][0],dense['ids'][0]),1):
        dense_rows.append({'id':doc_id,'text':doc,'metadata':meta,'score':float(1-dist),'dense_score':float(1-dist),'distance':float(dist),'dense_rank':rank})
    by_id={x['id']:x for x in dense_rows}
    if hybrid:
        all_rows=index.get(include=['documents','metadatas'])
        tokenized=[_tokens(x) for x in all_rows['documents']]
        bm25=BM25Okapi(tokenized); scores=bm25.get_scores(_tokens(question))
        order=sorted(range(len(scores)),key=lambda n:float(scores[n]),reverse=True)[:candidate_k]
        bm_rows=[]
        for rank,pos in enumerate(order,1):
            doc_id=all_rows['ids'][pos]
            row=by_id.get(doc_id) or {'id':doc_id,'text':all_rows['documents'][pos],'metadata':all_rows['metadatas'][pos],'score':0.0,'dense_score':0.0,'distance':1.0,'dense_rank':None}
            row['bm25_rank']=rank; by_id[doc_id]=row; bm_rows.append(row)
        ranks={x['id']:1/(60+x['dense_rank']) for x in dense_rows}
        ranks.update({doc_id:ranks.get(doc_id,0)+1/(60+rank) for rank,doc_id in enumerate([x['id'] for x in bm_rows],1)})
        candidates=[by_id[x] for x in ranks];
        for x in candidates: x['rrf_score']=ranks[x['id']]
        candidates.sort(key=lambda x:x['rrf_score'],reverse=True)
    else: candidates=dense_rows
    if rerank and candidates:
        scores=_reranker().predict([(question,x['text']) for x in candidates],show_progress_bar=False)
        for x,score in zip(candidates,scores): x['rerank_score']=float(score)
        candidates.sort(key=lambda x:x['rerank_score'],reverse=True)
    out=[]
    for rank,row in enumerate(candidates[:k],1): out.append({**row,'rank':rank,'method':'hybrid+rerank' if hybrid and rerank else 'hybrid' if hybrid else 'dense+rerank' if rerank else 'dense'})
    return out

