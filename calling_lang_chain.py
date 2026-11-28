from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.prompts import PromptTemplate
from rich import print

load_dotenv()

model = init_chat_model("groq:openai/gpt-oss-20b",temperature=1 , max_tokens=150)

state = input("Enter your state: ")

res = model.invoke(f"What is the capital of {state}?")
print(res.content)

template = PromptTemplate.from_template(
    "What is the capital of {state}?"
)

prompt = template.invoke({"state": "delhi"})

res = model.invoke(prompt)
print(res.content)