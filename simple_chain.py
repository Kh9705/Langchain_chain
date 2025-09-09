from langchain_mistralai import ChatMistralAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate

from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model=ChatMistralAI(model="mistral-tiny")

prompt=PromptTemplate(
    template='Generate 5 intersesting facts about {topic}',
    input_variables=['topic']
)


parser=StrOutputParser()

chain= prompt|model|parser

result=chain.invoke({'topic':'cricket'})

print(result)

#we have to download grandalf to make graphs
chain.get_graph().print_ascii() #to print structure of chain