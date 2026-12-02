import os
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI
from langchain_core.tracers import ConsoleCallbackHandler

#Carrega as variáveis de ambiente
load_dotenv()

#CONFIGURA LLM
llm = ChatOpenAI(
    model="gpt-5.4",
    temperature=0.5,
    api_key=os.getenv("CHAVE_API_KEY_OPENAI"))

#TRANSFORMA OS DADOS EM STR
parser = StrOutputParser()

modelo_cidade = ChatPromptTemplate.from_template(
    "Sugira uma cidade, dado o meu interesse por {interesse}"
)
modelo_restaurantes = ChatPromptTemplate.from_template(
    "Sugira restaurantes populares entre locais em {cidade} "
)

modelo_cultural = ChatPromptTemplate.from_template(
    "Sugira atividades e locais culturais em {cidade}"
)


#Cadeia principal 
cadeia = (
    #Cadeia para cada prompt template, ou seja, quebra o prompt em passos
    RunnablePassthrough.assign(cidade=modelo_cidade | llm | parser) 
    | RunnablePassthrough.assign(restaurantes=modelo_restaurantes | llm | parser)
    | RunnablePassthrough.assign(cultural=modelo_cultural | llm | parser)
        )

#invoca a cadeia com seus respectivos llm
resultado = cadeia.invoke({"interesse" : "praias"}, config={"callbacks" : [ConsoleCallbackHandler()]})

