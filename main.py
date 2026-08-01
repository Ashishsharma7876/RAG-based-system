from langchain_community.document_loaders import TextLoader
# from langchain_text_splitters import CharacterTextSplitter
# from langchain_text_splitters import TokenTextSplitter
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter=RecursiveCharacterTextSplitter(
             chunk_size=40,
             chunk_overlap=1,
             )
data = TextLoader("document loader/notes.txt",encoding="latin-1")


docs = data.load()
chunks=splitter.split_documents(docs)
print(chunks[0].page_content)
# for i in chunks:

#     print()
#     print()
#     print() 