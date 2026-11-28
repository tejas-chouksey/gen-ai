from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

model = init_chat_model("groq:openai/gpt-oss-20b", temperature=0)

print("welcome to chatbot type exit to quit")

while True:
    user_input = input("You : ask any think: ")
    if user_input == "exit":
        break

    response = model.invoke(user_input)

    print(f"Bot: {response.content}")