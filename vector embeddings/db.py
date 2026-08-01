import os
os.environ["MISTRAL_API_KEY"] = "kTp9qW4pMLhnWHFOnIMpnLauNK2iwlSr"
from langchain_community.vectorstores import Chroma
from langchain_mistralai import MistralAIEmbeddings
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

data = PyMuPDFLoader("document loader/ashu.pdf")
docs=data.load()


splitter=RecursiveCharacterTextSplitter(
             chunk_size=1000,
             chunk_overlap=100,
             )
chunks=splitter.split_documents(docs)
embeddings = MistralAIEmbeddings(model="mistral-embed")

vector_store= Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    persist_directory="chroma_db"

)