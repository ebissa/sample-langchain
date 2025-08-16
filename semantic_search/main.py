from langchain_core.documents import Document
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.vectorstores import InMemoryVectorStore


from langchain_google_genai import GoogleGenerativeAIEmbeddings

load_dotenv()


file_path = "./pdfs/nke-10k-2023.pdf"
loader = PyPDFLoader(file_path)
docs = loader.load()
# print(f"Loaded {len(docs)} documents from {file_path}")
# print(f"{docs[0].page_content[:200]}\n")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, chunk_overlap=200, add_start_index=True
)
all_splits = text_splitter.split_documents(docs)


embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

# vector_1 = embeddings.embed_query(all_splits[0].page_content)
# vector_2 = embeddings.embed_query(all_splits[1].page_content)

vector_store = InMemoryVectorStore(embeddings)

ids = vector_store.add_documents(documents=all_splits[0:30])


# print(f"Added {ids[0]} documents to the vector store.")
# results = vector_store.similarity_search(
#     "How many distribution centers does Nike have in the US?"
# )

# results = vector_store.similarity_search_with_score("What was Nike's revenue in 2023?")
# doc, score = results[0]

retriever = vector_store.as_retriever(
    search_type="similarity",
    search_kwargs={"k": 1},
)

res=retriever.batch(
    [
        "How many distribution centers does Nike have in the US?",
        "When was Nike incorporated?",
    ],
)
# print(f"Score: {score}\n")
# print(doc)
print("result",res)

# print(results[0])



# assert len(vector_1) == len(vector_2)
# print(f"Generated vectors of length {len(vector_1)}\n")
# print(vector_1[:10])


# print(f"Total splits: {len(all_splits)}")
# print(docs[0])
# documents = [
#     Document(
#         page_content="Dogs are great companions, known for their loyalty and friendliness.",
#         metadata={"source": "mammal-pets-doc"},
#     ),
#     Document(
#         page_content="Cats are independent pets that often enjoy their own space.",
#         metadata={"source": "mammal-pets-doc"},
#     ),
# ]