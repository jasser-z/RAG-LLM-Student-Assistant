import re, pymupdf
def parse_and_preprocess(paths):
    pages=[]
    for path in paths:
        with pymupdf.open(path) as doc:
            for i,page in enumerate(doc):
                raw=page.get_text('text')
                clean=raw.replace('-\n','').replace('\u00ad','')
                clean=re.sub(r'(?<!\n)\n(?!\n)',' ',clean)
                clean=re.sub(r'[ \t]+',' ',clean)
                clean=re.sub(r'\n{3,}','\n\n',clean).strip()
                if clean: pages.append({'source':path.name,'page':i+1,'raw':raw,'text':clean})
    return pages
