import os
from dotenv import load_dotenv
from langchain_core.messages import HumanMessage,SystemMessage
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field



load_dotenv()


llm = init_chat_model("gemini-2.5-flash", model_provider="google_genai")

tagging_prompt=ChatPromptTemplate.from_template(    """
Extract the desired information from the following passage.

Only extract the properties mentioned in the 'Classification' function.

Passage:
{input}
""")

class Classification(BaseModel):
    sentiment: str= Field(description="The sentiment of the text",enum=["happy", "neutral", "sad"])
    aggressivness: int= Field(description="How aggressive the text is on a scale from 1 to 10",enum=[1, 2, 3, 4, 5])
    language: str = Field(description="The language of the text",enum=["english", "spanish", "french", "german", "italian"])

structured_llm=llm.with_structured_output(Classification)


inp = "Estoy increiblemente contento de haberte conocido! Creo que seremos muy buenos amigos!"
prompt = tagging_prompt.invoke({"input": inp})
response = structured_llm.invoke(prompt)
print(response.model_dump())