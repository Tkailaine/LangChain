import os
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import ChatOpenAI
from langchain_core.tracers import ConsoleCallbackHandler
from pydantic import Field, BaseModel
from langchain_core.output_parsers import JsonOutputParser

#Carrega as variáveis de ambiente
load_dotenv()

#Classe destino, estruturamos os dados e a descrição de cada campo
class Destino(BaseModel):
    cidade: str = Field(description="Cidade a visitar")
    motivo: str = Field(description="Motivo pelo qual é interessante visitar essa cidade")

#Classe restaurante, estruturamos os dados e a descrição de cada campo
class Restaurante(BaseModel):
    cidade: str = Field(description="Cidade a visitar")
    restaurantes: str = Field(description="Restaurantes populares pelos locais")
    

#CONFIGURA LLM
llm = ChatOpenAI(
    model="gpt-5.4",
    temperature=0.5,
    api_key=os.getenv("CHAVE_API_KEY_OPENAI"))

#PARSEADOR PARA ESTRUTURAR EM JSON CIDADE
parseador_cidade = JsonOutputParser(pydantic_object=Destino)
#PARSEADOR PARA ESTRUTURAR EM JSON RESTAURANTE
parseador_restaurante = JsonOutputParser(pydantic_object=Restaurante)


modelo_cidade = PromptTemplate(
    template="""Sugira uma cidade, dado o meu interesse por {interesse}
    {formatacao_de_saida}
    """,
    input_variables=["interesse"],
    partial_variables={"formatacao_de_saida": parseador_cidade.get_format_instructions()},
)
modelo_restaurantes = PromptTemplate(
    template="""Sugira restaurantes populares entre locais em {cidade} 
    {formatacao_de_saida}""",
    partial_variables={"formatacao_de_saida": parseador_restaurante.get_format_instructions()},
)

modelo_cultural = PromptTemplate(
    template="Sugira atividades e locais culturais em {cidade}",
)


#Cadeia principal 
cadeia = (
    #Cadeia para cada prompt template, ou seja, quebra o prompt em passos
    RunnablePassthrough.assign(cidade=modelo_cidade | llm | parseador_cidade) 
    | RunnablePassthrough.assign(restaurantes=modelo_restaurantes | llm | parseador_restaurante)
    | RunnablePassthrough.assign(cultural=modelo_cultural | llm | StrOutputParser())
        )

#invoca a cadeia com seus respectivos llm
resultado = cadeia.invoke({"interesse" : "praias"}, config={"callbacks" : [ConsoleCallbackHandler()]})

