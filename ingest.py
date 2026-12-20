from rag.pipeline import ingest
def main():
    pages,chunks,index=ingest(); print(f'Pages: {len(pages)} | Chunks: {len(chunks)} | Vecteurs: {index.count()}')
if __name__=='__main__': main()
