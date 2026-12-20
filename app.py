import json
from pathlib import Path
import streamlit as st
import pymupdf
from rag.config import REFUSAL_THRESHOLD,EMBED_MODEL,CHUNK_SIZE,CHUNK_OVERLAP
from rag.indexing import load_index
from rag.pipeline import ingest,answer_question
from rag.loading import load_documents
from rag.parsing import parse_and_preprocess
from rag.chunking import chunk_documents

st.set_page_config(page_title='Assistant RAG',layout='wide')
st.title('Assistant documentaire RAG')
if 'index' not in st.session_state:
    with st.spinner('Construction de l’index documentaire...'):
        idx=load_index()
        if idx is None or idx.count()==0:
            try: st.session_state.pages,st.session_state.chunks,idx=ingest()
            except Exception as e: st.error(f'Indexation impossible : {e}'); st.stop()
        else:
            st.session_state.pages=parse_and_preprocess(load_documents())
            st.session_state.chunks=chunk_documents(st.session_state.pages)
    st.session_state.index=idx
if 'history' not in st.session_state: st.session_state.history=[]
with st.sidebar:
    diagnostic=st.toggle('Mode diagnostic',value=True)
    hybrid_enabled=st.toggle('Recherche hybride BM25 + dense',value=False)
    rerank_enabled=st.toggle('Reranking multilingue',value=False)
    if st.button('Effacer l’historique'): st.session_state.history=[]
    st.caption(f'Refus selon le seuil dense calibré : {REFUSAL_THRESHOLD:.3f}')
tabs=st.tabs(['Assistant','Inspecteur du pipeline'])
with tabs[0]:
    for item in st.session_state.history[:-1]:
        with st.chat_message('user'): st.write(item['question'])
        with st.chat_message('assistant'):
            st.write(item['answer'])
            for source in item['sources']:
                chunk=source['chunk']
                st.markdown(f"**[S{source['id']}]** {chunk['metadata']['source']} p.{chunk['metadata']['page']}")
                with st.expander('Texte cité'): st.write(chunk['text'])
    if st.session_state.history:
        item=st.session_state.history[-1]
        with st.container(key='answer_section'):
            with st.chat_message('user'): st.write(item['question'])
            with st.chat_message('assistant'):
                st.write(item['answer'])
                for source in item['sources']:
                    chunk=source['chunk']
                    st.markdown(f"**[S{source['id']}]** {chunk['metadata']['source']} p.{chunk['metadata']['page']}")
                    with st.expander('Texte cité'): st.write(chunk['text'])
        if diagnostic:
            with st.container(key='diagnostic_section'):
                st.subheader('Top-k récupéré pour cette question')
                st.caption(f"Question : {item['question']} | méthode : {item['method']}")
                for hit in item['hits']:
                    st.markdown(f"**Rang {hit['rank']}** | score dense {hit.get('dense_score',hit.get('score',0)):.3f} | {hit['metadata']['source']} p.{hit['metadata']['page']} | {hit['metadata']['chunk_id']}")
                    if 'rrf_score' in hit: st.caption(f"RRF={hit['rrf_score']:.5f} | BM25 rank={hit.get('bm25_rank','-')}")
                    if 'rerank_score' in hit: st.caption(f"Cross-encoder={hit['rerank_score']:.3f}")
                    with st.expander('Texte'): st.write(hit['text'])
    question=st.chat_input('Posez une question sur le corpus')
    if question and question.strip():
        with st.spinner('Recherche documentaire et génération...'):
            answer,sources,hits=answer_question(question,st.session_state.index,hybrid=hybrid_enabled,rerank=rerank_enabled)
        method='hybrid+rerank' if hybrid_enabled and rerank_enabled else 'hybrid' if hybrid_enabled else 'dense+rerank' if rerank_enabled else 'dense'
        st.session_state.history.append({'question':question,'answer':answer,'sources':sources,'hits':hits,'method':method})
        st.rerun()
with tabs[1]:
    docs_manifest=json.loads((Path(__file__).resolve().parent/'data'/'sources.json').read_text(encoding='utf-8'))
    by_file={item['file']:item for item in docs_manifest}
    with st.container(key='documents_section'):
        st.subheader('Documents chargés')
        for path in load_documents():
            with pymupdf.open(path) as pdf: page_count=len(pdf)
            meta=by_file.get(path.name,{})
            st.markdown(f"**{meta.get('title',path.stem)}** | {path.name} | PDF | {page_count} pages | [Source]({meta.get('url','#')})")
    pages=st.session_state.pages
    with st.container(key='extraction_section'):
        st.subheader('Texte extrait et prétraité')
        if pages:
            page=next((p for p in pages if p['raw']!=p['text']),pages[0])
            changed=page['raw']!=page['text']
            st.caption(f"{page['source']} page {page['page']} | retour de ligne normalisé : {'oui' if changed else 'non'}")
            left,right=st.columns(2)
            left.text_area('Avant nettoyage',page['raw'][:1800],height=330,key='before_cleaning')
            right.text_area('Après nettoyage',page['text'][:1800],height=330,key='after_cleaning')
    with st.container(key='chunks_section'):
        st.subheader(f'Chunks : {len(st.session_state.chunks)} | chunk_size={CHUNK_SIZE}, overlap={CHUNK_OVERLAP} caractères')
        for i,chunk in enumerate(st.session_state.chunks[:2],1):
            st.markdown(f'**Chunk {i}**')
            st.json(chunk['metadata'])
            st.write(chunk['text'])
    with st.container(key='indexing_section'):
        st.subheader('Indexation')
        vectors=st.session_state.index.get(limit=1,include=['embeddings'])['embeddings']
        dimension=len(vectors[0]) if len(vectors) else 0
        st.write(f"Vecteurs : {st.session_state.index.count()} | Modèle : {EMBED_MODEL} | Dimension : {dimension} | Chroma HNSW cosine")
