from .config import DATA
def load_documents(): return sorted(DATA.glob('*.pdf'))
