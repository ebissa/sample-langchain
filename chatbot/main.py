import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import Start,MessageState,StateGraph




load_dotenv()

model = init_chat_model("gemini-2.5-flash", model_provider="google_genai")

# model.invoke(
#     [
#         HumanMessage(content="Hi! I'm Bob"),
#         AIMessage(content="Hello Bob! How can I assist you today?"),
#         HumanMessage(content="What's my name?"),
#     ]
# )

# Define a new graph
workflow = StateGraph(state_schema=MessageState)

def call_model(state: MessageState) -> MessageState:
    # Call the model with the messages in the state
    response = model.invoke(state.messages)
    return {"messages":response}

workflow.add_edge(START, "model")
wordflow.add_node('model', call_model)

# Add a memory saver to the graph
memory= MemorySaver()
app=workflow.compile(checkpoint=memory)