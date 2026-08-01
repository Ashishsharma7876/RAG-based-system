from dotenv import load_dotenv
load_dotenv()
from langchain_mistralai import MistralAIEmbeddings
embeddings = MistralAIEmbeddings(model="mistral-embed")
from langchain.chat_models import init_chat_model
from langchain_community.vectorstores import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import RecursiveCharacterTextSplitter


model = init_chat_model(
    "mistral-small-2506",
    model_provider="mistralai"   
)

vectors=Chroma(
    persist_directory="chroma_db",
    embedding_function=embeddings
)

retriever=vectors.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k":1,
        "fetch_k":10,
        "lambda_mult":0.5
        }
    )


template=ChatPromptTemplate.from_messages([("system","you are a helpful ai who gives the answers of questions based on the given data ."
"if you don't know the answer say you don't know. if the data is not relevant to the question say data is not relevant. "),
                                 ("human",
                                  """
                                  context: {context}
                                  question: {question}""")])

print("write 0 to exit")
while True:
    question=input("enter your question: ")
    if question=="0":
        break
    docs = retriever.invoke(question)
    context="".join(
        [doc.page_content for doc in docs]
        )
    final=template.invoke(
        context=context,
        question=question
    )
    response=model.invoke(final)
    print(response.content) 
