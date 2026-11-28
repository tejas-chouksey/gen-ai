from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import CommaSeparatedListOutputParser
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

list_parser = CommaSeparatedListOutputParser()

model = init_chat_model("groq:openai/gpt-oss-120b", temperature=0.7)

template2 = ChatPromptTemplate.from_template(
    "Give 4 popular programming languages.\n{format_instructions}"
)
prompt2 = template2.invoke({
    "format_instructions": list_parser.get_format_instructions(),
})
res2 = model.invoke(prompt2)

languages = list_parser.invoke(res2)
print(languages)







model = init_chat_model("groq:openai/gpt-oss-120b", temperature=0.7)
res = model.invoke(input("Enter your question: "))