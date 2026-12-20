from pathlib import Path
import json,os
from dotenv import load_dotenv
ROOT=Path(__file__).resolve().parents[1]
load_dotenv(ROOT/'.env')
DATA=ROOT/'data'; DB=ROOT/'chroma_db'
EMBED_MODEL='intfloat/multilingual-e5-small'; CHUNK_SIZE=800; CHUNK_OVERLAP=120; TOP_K=4
CALIBRATION_FILE=ROOT/'eval'/'calibration.json'
def _threshold():
    try:
        return float(json.loads(CALIBRATION_FILE.read_text(encoding='utf-8'))['threshold'])
    except (OSError,ValueError,KeyError,TypeError):
        return float(os.getenv('RAG_REFUSAL_THRESHOLD','0.83'))
REFUSAL_THRESHOLD=_threshold()
RERANK_MODEL='cross-encoder/mmarco-mMiniLMv2-L12-H384-v1'
