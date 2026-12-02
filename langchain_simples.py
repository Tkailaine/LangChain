import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate

#Carrega as variáveis de ambiente
load_dotenv()

numero_de_dias = 7
qtd_familia = 4
qtd_crianca = 1
atividade = "praia"
destino = "Ilha Bela São Paulo"

#PROMPT PARA LLM
#prompt = f"Crie um roteiro de viagem para {destino} de {numero_de_dias} dias para uma família de {qtd_familia} pessoas, sendo {qtd_crianca} criança(s), que gostam de {atividade}."#

modelo_do_prompt = PromptTemplate.from_template(
    " Crie um roteiro de viagem para {destino} de {dias} dias para uma família de {familia} pessoas, sendo {crianca} criança(s), que gostam de {atividade}. "
)

prompt = modelo_do_prompt.format(destino=destino, dias=numero_de_dias, familia=qtd_familia, crianca=qtd_crianca, atividade=atividade)

#CONFIGURA LLM
llm = ChatOpenAI(
    model="gpt-5.4",
    temperature=0.5,
    api_key=os.getenv("CHAVE_API_KEY_OPENAI"))

#INVOCA A LLM
resposta = llm.invoke(prompt)
print(resposta.content)