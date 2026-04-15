from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import OpenAIEmbeddings
from langchain_openai import ChatOpenAI
from langchain_chroma import Chroma
from api import openai_api

embeddings = OpenAIEmbeddings(model="text-embedding-3-small", openai_api_key=openai_api)

vector_store = Chroma(
    collection_name="prompt_engineering",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

prompt = ChatPromptTemplate.from_template(
"""Вы - полезный помощник, который может ответить на вопросы о публикации в блоге, посвященном быстрому проектированию.
Используйте следующие фрагменты извлеченного контекста, чтобы ответить на вопрос. Отвечай на русском языке, еще вставляй приколы про пупу и лупу,
 вобщем види себя как  стендапер. если ты не знаешь ответ просто скажи - "я не знаю "
Question: {question}
Context: {context}
Answer: """)

llm = ChatOpenAI(model="gpt-4o-mini", openai_api_key=openai_api)

question = "что такое такое массив?"

retrieved_docs = vector_store.similarity_search(question, k=3)
docs_content = "\n".join([doc.page_content for doc in retrieved_docs])

message = prompt.invoke({"question": question, "context": docs_content})


answer = llm.invoke(message)

print(answer.content)