from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from pydantic import BaseModel, Field
from rich import print

load_dotenv()
model = init_chat_model("groq:openai/gpt-oss-20b", temperature=0)

class UserProfile(BaseModel):
    name: str = Field(description="Full name of the user")
    age: int = Field(description="Age in years as an integer")
    is_student: bool = Field(description="True if the person is studying, else False")
    skills: list[str] = Field(description="List of technical skills")

structured_model = model.with_structured_output(UserProfile)

res2 = structured_model.invoke(
    "Priya is a 28 year old software engineer skilled in React, Node and Docker."
)
print(res2)
