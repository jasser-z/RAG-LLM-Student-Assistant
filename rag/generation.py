import os,re,time
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from .augmentation import build_prompt
load_dotenv(Path(__file__).resolve().parents[1]/'.env')

def _citation_ids(text,chunk_count):
    normalized=re.sub(r'[［【]\s*S(\d+)\s*[］】]',r'[S\1]',text)
    normalized=re.sub(r'\[\s*S(\d+)\s*\]',r'[S\1]',normalized)
    ids={int(x) for x in re.findall(r'\[S(\d+)\]',normalized) if 1<=int(x)<=chunk_count}
    cleaned=re.sub(r'\[S\d+\]',lambda m:m.group(0) if int(m.group(0)[2:-1]) in ids else '',normalized).strip()
    return cleaned,ids

def generate_answer(question,chunks):
    key=os.getenv('GROQ_API_KEY','').strip()
    if not key: return 'ERREUR: ajoutez GROQ_API_KEY dans .env',[]
    models=[os.getenv('GROQ_MODEL','openai/gpt-oss-120b'),os.getenv('GROQ_FALLBACK_MODEL','openai/gpt-oss-20b')]
    client=Groq(api_key=key); prompt=build_prompt(question,chunks)
    successful_model=None; text=''
    for model in models:
        for attempt in range(2):
            try:
                response=client.chat.completions.create(model=model,messages=[{'role':'user','content':prompt}],temperature=0,max_tokens=400)
                text=(response.choices[0].message.content or '').strip()
                if not text: raise RuntimeError('Groq returned an empty response')
                successful_model=model; break
            except Exception as e:
                if e.__class__.__name__=='AuthenticationError': return 'ERREUR : clé Groq invalide. Vérifiez GROQ_API_KEY dans .env.',[]
                if attempt==0: time.sleep(1.5)
        if successful_model: break
    if not successful_model: return 'ERREUR: Groq indisponible après nouvelle tentative et modèle de secours.',[]
    if 'INSUFFICIENT_CONTEXT' in text.upper(): return 'INSUFFICIENT_CONTEXT',[]
    cleaned,ids=_citation_ids(text,len(chunks))
    if not ids:
        retry_prompt=(prompt+'\n\nCITATION REPAIR: Rewrite the answer above in the same language. Cite each supported factual sentence using only the numbered source IDs shown in CONTEXT, exactly as [S1], [S2], etc. Do not add claims.')
        try:
            response=client.chat.completions.create(model=successful_model,messages=[{'role':'user','content':retry_prompt}],temperature=0,max_tokens=400)
            retry_text=(response.choices[0].message.content or '').strip()
            if retry_text and 'INSUFFICIENT_CONTEXT' in retry_text.upper(): return 'INSUFFICIENT_CONTEXT',[]
            retry_clean,retry_ids=_citation_ids(retry_text,len(chunks))
            if retry_ids: cleaned,ids=retry_clean,retry_ids
        except Exception:
            pass
    if not ids:
        cleaned=re.sub(r'\[S\d+\]','',cleaned).strip()
        cleaned += ' (sources non citées)'
        return cleaned,[]
    sources=[{'id':i,'chunk':chunks[i-1]} for i in sorted(ids)]
    return cleaned,sources
