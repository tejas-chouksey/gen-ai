from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from rich import print

load_dotenv()
model = init_chat_model("groq:openai/gpt-oss-20b", temperature=0)

class UserProfile(BaseModel):
    name: str = Field(description="Full name of the user")
    age: int = Field(description="Age in years as an integer")
    is_student: bool = Field(description="True if the person is studying, else False")
    skills: list[str] = Field(description="List of technical skills")

parser = PydanticOutputParser(pydantic_object=UserProfile)

template = ChatPromptTemplate.from_template(
    "Extract the user profile from this text: {bio}\n{format_instructions}"
)
prompt = template.invoke({
    "bio": "Aman is a 21 year old college student who knows Python and FastAPI.",
    "format_instructions": parser.get_format_instructions(),
})
res1 = model.invoke(prompt)

profile = parser.invoke(res1)
print(profile)