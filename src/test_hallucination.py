from dotenv import load_dotenv
from langchain_groq import ChatGroq

load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)

answer = llm.invoke("Quel est le couple de serrage maximal indiqué dans la procédure PRC-ASM-042 de l'entreprise NovaMeca ?")

print(answer.content)
print("---")
print("Tokens :", answer.usage_metadata)