from langchain_mistralai import ChatMistralAI
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate

from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model=ChatMistralAI(model="mistral-tiny")

prompt1=PromptTemplate(
    template="Generate a detailed report on {topic}",
    input_variables=['topic']
)
prompt2=PromptTemplate(
    template="Generate a 5 point summary of one line each from following text \n {text}",
    input_variables=['text']
)


parser=StrOutputParser()

chain=prompt1|model|parser|prompt2|model|parser 

result=chain.invoke({'topic':'Unemployment in India'})

print(result)

chain.get_graph().print_ascii()