import os
from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage,trim_messages
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import START,MessagesState,StateGraph
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
import asyncio
from typing_extensions import Annotated, TypedDict
from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages
from typing import Sequence



async def main():
    load_dotenv()

    class State(TypedDict):
        messages: Annotated[Sequence[BaseMessage], add_messages]
        language: str

    model = init_chat_model("gemini-2.5-flash", model_provider="google_genai")

    # model.invoke(
    #     [
    #         HumanMessage(content="Hi! I'm Bob"),
    #         AIMessage(content="Hello Bob! How can I assist you today?"),
    #         HumanMessage(content="What's my name?"),
    #     ]
    # )

    # Define a new graph
    # workflow = StateGraph(state_schema=MessagesState)

    trimmer = trim_messages(
    max_tokens=65,
    strategy="last",
    token_counter=model,
    include_system=True,
    allow_partial=False,
    start_on="human",
    )

    workflow = StateGraph(state_schema=State)

    prompt_template = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful assistant. Answer all questions to the best of your ability in {language}.",
            ),
            MessagesPlaceholder(variable_name="messages"),
        ]
    )

    # Async function for node:
    def call_model(state: State) -> State:
        # Call the model with the messages in the state

        trimmed_messages = trimmer.invoke(state["messages"])
        print(f"Messages after trimming: {len(trimmed_messages)}")
        print("Remaining messages:")
        for msg in trimmed_messages:
            print(f"  {type(msg).__name__}: {msg.content}")
        prompt = prompt_template.invoke(
            {"messages": trimmed_messages, "language": state["language"]}
        )
        response = model.invoke(prompt)
        

        # prompt = prompt_template.invoke(state)
        # response = model.invoke(prompt)
        return {"messages":[response]}

    workflow.add_edge(START, "model")
    workflow.add_node('model', call_model)

    # Add a memory saver to the graph
    memory= MemorySaver()
    app=workflow.compile(checkpointer=memory)

    config = {"configurable": {"thread_id": "abc456"}}
    query = "Hi! I'm Ebissa."
    language = "Spanish"

    # config = {"configurable": {"thread_id": "abc123"}}


    # # test
    # query = "Hi! I'm ebissa."

    # input_messages = [HumanMessage(query)]
    # output = await app.ainvoke({"messages": input_messages}, config)
    # output["messages"][-1].pretty_print()  


    # query = "What's my name?"

    # input_messages = [HumanMessage(query)]
    # output =await  app.ainvoke({"messages": input_messages}, config)
    # output["messages"][-1].pretty_print()

    messages = [
    SystemMessage(content="you're a good assistant"),
    HumanMessage(content="hi! I'm bob"),
    AIMessage(content="hi!"),
    HumanMessage(content="I like vanilla ice cream"),
    AIMessage(content="nice"),
    HumanMessage(content="whats 2 + 2"),
    AIMessage(content="4"),
    HumanMessage(content="thanks"),
    AIMessage(content="no problem!"),
    HumanMessage(content="having fun?"),
    AIMessage(content="yes!"),
]


    # input_messages = [HumanMessage(query)]
    # output = app.invoke(
    # {"messages": input_messages, "language": language},
    # config,
    # )
    # output["messages"][-1].pretty_print()



    # input_messages = [HumanMessage(query)]
    # output = app.invoke(
    #     {"messages": input_messages},
    #     config,
    # )
    # output["messages"][-1].pretty_print()


    # config = {"configurable": {"thread_id": "abc567"}}
    # query = "What is my name?"
    # language = "English"

    # input_messages = messages + [HumanMessage(query)]
    # output = app.invoke(
    #     {"messages": input_messages, "language": language},
    #     config,
    # )
    # output["messages"][-1].pretty_print()

    config = {"configurable": {"thread_id": "abc789"}}
    query = "Hi I'm Todd, please tell me a joke."
    language = "English"

    input_messages = [HumanMessage(query)]
    for chunk, metadata in app.stream(
        {"messages": input_messages, "language": language},
        config,
        stream_mode="messages",
    ):
        if isinstance(chunk, AIMessage):  # Filter to just model responses
            print(chunk.content, end="|")



    
if __name__ == "__main__":
    asyncio.run(main())