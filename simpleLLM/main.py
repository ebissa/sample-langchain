import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage,SystemMessage
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate


load_dotenv()


model = init_chat_model("gemini-2.5-flash",model_provider="google_genai")
system_template = "traslate the following english to {language}"
prompt_template= ChatPromptTemplate.from_messages([("system",system_template),("human","{text}")])
prompt= prompt_template.invoke(
    {
        "language":"italian",
        "text":"I love you beautiful"
    }
)
# messages=[
#     SystemMessage("translate the follwing english to italian"),
#     HumanMessage("I love you beutiful"),
# ]

responce=model.invoke(prompt)
print(responce.content)
print(responce)