from langchain_text_splitters import RecursiveCharacterTextSplitter
from .config import CHUNK_SIZE,CHUNK_OVERLAP
def chunk_documents(pages):
    splitter=RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE,chunk_overlap=CHUNK_OVERLAP,add_start_index=True); chunks=[]
    for p in pages:
        for i,d in enumerate(splitter.create_documents([p['text']])):
            chunks.append({'text':d.page_content,'metadata':{'source':p['source'],'page':p['page'],'chunk_id':f"{p['source']}:{p['page']}:{i}",'start_index':d.metadata['start_index']}})
    return chunks
