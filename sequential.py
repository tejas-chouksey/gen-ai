from typing import TypedDict

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, START, StateGraph
from rich import print

# Load environment variables
load_dotenv()


# 1. Define State
class State(TypedDict):
    raw_input: str
    edited_text: str
    script_text: str
    final_output: str


# 2. Initialize Groq Model
model = init_chat_model("groq:openai/gpt-oss-20b", temperature=0)


# 3. Editor Node
def editor_node(state: State):
    """Stage 1: Fixes grammar and spelling."""

    prompt = ChatPromptTemplate.from_template("""
    You are an expert copyeditor.

    Fix the grammar and spelling of the Hinglish text below.
    Keep it in Hinglish, do not translate.
    Keep the meaning and tone.
    Return only the edited text.

    Text:
    {text}
    """)

    chain = prompt | model | StrOutputParser()

    edited_text = chain.invoke({
        "text": state["raw_input"]
    })

    return {"edited_text": edited_text}


# 4. Scriptwriter Node
def scriptwriter_node(state: State):
    """Stage 2: Converts the edited text into a video script."""

    prompt = ChatPromptTemplate.from_template("""
    You are a YouTube scriptwriter.

    Turn the text below into a short, punchy video script
    that sounds like a person speaking.

    Keep it in Hinglish.
    Start with a strong hook.
    Then give the key points.
    End with a short closing line.

    Return only the script.

    Text:
    {text}
    """)

    chain = prompt | model | StrOutputParser()

    script_text = chain.invoke({
        "text": state["edited_text"]
    })

    return {"script_text": script_text}


# 5. Translator Node
def translator_node(state: State):
    """Stage 3: Translates the Hinglish script into English."""

    prompt = ChatPromptTemplate.from_template("""
    You are a professional translator.

    Translate the Hinglish script below into natural,
    simple English.

    Do not translate word by word.
    Keep the energy high.
    Return only the English script.

    Script:
    {text}
    """)

    chain = prompt | model | StrOutputParser()

    final_output = chain.invoke({
        "text": state["script_text"]
    })

    return {"final_output": final_output}


# 6. Build LangGraph Workflow
graph = StateGraph(State)

# Add Nodes
graph.add_node("editor", editor_node)
graph.add_node("scriptwriter", scriptwriter_node)
graph.add_node("translator", translator_node)

# Add Edges
graph.add_edge(START, "editor")
graph.add_edge("editor", "scriptwriter")
graph.add_edge("scriptwriter", "translator")
graph.add_edge("translator", END)


# 7. Compile Graph
app = graph.compile()


# 8. Run Workflow
result = app.invoke({
    "raw_input": """
    subha jldi uthke walk pe jao, mind fresh rehta hai
    aur body bhi strong. pani khub piyo, ghar ka khana kao
    aur 8 ghnte soo, healty rehna hai to bas itna kaafi hai
    """
})


# 9. Print Final Output
print("\n[bold green]Final English Script:[/bold green]\n")
print(result["final_output"])