"""from langchain_core.prompts import ChatPromptTempalte

template = CahtPromptTemplate.from_template([
    ("system", "answer in one word"),
    ("user", "What is the capital of {state}?"),
])
prompt = template.invoke({"state":"punjab"})
res = model.invoke(prompt)
print(res.content)"""