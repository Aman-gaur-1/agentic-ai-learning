import os

from dotenv import load_dotenv
from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate
from langchain_nvidia_ai_endpoints import NVIDIAEmbeddings
from langchain_nvidia_ai_endpoints import ChatNVIDIA
from langchain_pinecone import PineconeVectorStore


load_dotenv()
print("Initializing components.....")

embeddings = NVIDIAEmbeddings(model="nvidia/nemotron-3-embed-1b")
llm = ChatNVIDIA(model='nvidia/nemotron-3.5-lightning-30b-a3b',timeout=180)

vectorstore = PineconeVectorStore(index_name= os.environ['PINECONE_INDEX_NAME'], embedding=embeddings)

retriever = vectorstore.as_retriever(search_kwargs={'k':3})


prompt_template = ChatPromptTemplate.from_template(
    """Answer the question based only on the following context:
    {context}
    Question: {question}
     
     Provide a details answer:"""
)


def format_doc(docs):
    """Format retrieved documents into a single string"""
    return '\n\n'.join(doc.page_content for doc in docs)


def retrieval_chain_without_lcel(query: str):

    """Simple retrieval chain without LCEL.

    Manually retrieves documents, formats them, and generates a response.

    Limitations:
    - Manual Step-by-step execution
    - No built-in streaming support
    - No async support without additional code
    - harder to compose with other chain
    - More verbose and error-prone"""

    docs = retriever.invoke(query)
    context = format_doc(docs)
    messages = prompt_template.format_messages(context=context, question=query)
    response = llm.invoke(messages)

    return response.content

if __name__ == "__main__":
    print('Retrieving....')

    query = "What does this blog say about Data Analytics?"

    print('\n' + '=' * 70)
    print("Implementation 0: Raw LLM Invocation (No Rag)")
    print('=' * 70)
    result_raw = llm.invoke([HumanMessage(content=query)])
    print('\n Answer')
    print(result_raw.content)

    print('\n' + '=' * 70)
    print("Implementation 1: Without LCEL")
    print('=' * 70)
    result_without_lcel = retrieval_chain_without_lcel(query)
    print('\n Answer')
    print(result_without_lcel)










