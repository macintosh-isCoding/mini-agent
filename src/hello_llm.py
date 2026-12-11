from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)

prompt = [("system", "Tu es un assistant pour des ingénieurs industriels. Répond en français en 3 phrase maximum."),
          ("human", "C'est quoi un PLM (Product Lifecycle Management) ?")
          ]

answer = llm.invoke(prompt)

print(answer.content)
print("---")
print("Tokens :", answer.usage_metadata)