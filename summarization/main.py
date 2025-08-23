import os
from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader
from langchain.chat_models import init_chat_model
from langchain.chains.combine_documents.stuff import create_stuff_documents_chain
from langchain.chains.llm import LLMChain
from langchain_core.prompts import ChatPromptTemplate,SystemMessagePromptTemplate, HumanMessagePromptTemplate
from langchain import hub
from langchain_text_splitters import CharacterTextSplitter



load_dotenv()
loader = WebBaseLoader("https://lilianweng.github.io/posts/2023-06-23-agent/")
docs = loader.load()
llm = init_chat_model("gemini-2.5-flash", model_provider="google_genai")


# Define prompt
prompt = ChatPromptTemplate.from_messages(
    [("system", "you are a helpful assistant"),("human", "Write a concise summary of the following:\n\n{context}")]
)

# map_prompt = ChatPromptTemplate.from_messages(
#     [("system", "you are a helpful assistant"),("human", "Write a concise summary of the following:\\n\\n{context}")]
# )

map_prompt = hub.pull("rlm/map-prompt")

# Instantiate chain
chain = create_stuff_documents_chain(llm, prompt)

# Invoke chain
# result = chain.invoke({"context": docs})
# # print(result)


# for token in chain.stream({"context": docs}):
#     print(token, end="|")


# Map-Reduce: summarize long texts via parallelization

map_prompt = hub.pull("rlm/map-prompt")

# Also available via the hub: `hub.pull("rlm/reduce-prompt")`
reduce_template = """
The following is a set of summaries:
{docs}
Take these and distill it into a final, consolidated summary
of the main themes.
"""

reduce_prompt = ChatPromptTemplate([("human", reduce_template)])



text_splitter = CharacterTextSplitter.from_tiktoken_encoder(
    chunk_size=1000, chunk_overlap=0
)
split_docs = text_splitter.split_documents(docs)
print(f"Generated {len(split_docs)} documents.")

