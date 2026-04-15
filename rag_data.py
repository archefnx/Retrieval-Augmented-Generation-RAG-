import bs4
from api import openai_api

from langchain_community.document_loaders import WebBaseLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
from api import openai_api

bs4_strainer = bs4.SoupStrainer(class_=("post-title", "post-header", "post-content"))
loader = WebBaseLoader(
    web_paths=('https://habr.com/ru/sandbox/275642',),
    # bs_kwargs={"parse_only": bs4_strainer}
)


docs = loader.load()
print(f"Total characters: {len (docs[0].page_content)}")
print(f"content: {docs[0]}")

text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200, add_start_index=True)

all_splits = text_splitter.split_documents(docs)

print(f"Total splits: {len(all_splits)}")

embeddings = OpenAIEmbeddings(model="text-embedding-3-small", openai_api_key= openai_api)

vector_store = Chroma(
    collection_name="prompt_engineering",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

ids = vector_store.add_documents(all_splits)

print(f"Total ids: {len(ids)}")




