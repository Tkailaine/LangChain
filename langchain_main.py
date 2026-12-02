from langchain_core.chat_history import InMemoryChatMessageHistory
import os
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough, RunnableWithMessageHistory, config
from langchain_openai import ChatOpenAI
from langchain_core.tracers import ConsoleCallbackHandler
from langchain_core.output_parsers import StrOutputParser

#Carrega as variáveis de ambiente
load_dotenv()

#CONFIGURA LLM
llm = ChatOpenAI(
    model="gpt-5.4",
    temperature=0.5,
    api_key=os.getenv("CHAVE_API_KEY_OPENAI"))


#PLACEHOLDER É USADO PARA CONSULTAR INFORMAÇÕES/MENSAGENS DURANTE A AUTOMAÇÃO
prompt_sugestao = ChatPromptTemplate.from_messages(
    [
        ("system", "Você é um guia de viagem especializado para passeios brasileiros. Apresente-se como luke no início e resuma sempre as respostas em até 50 palavras"),
        ("placeholder", "{historico}"),
        ("human", "{query}")
    ]
)

#OUTRA FORMA DE MONTAR CADEIA
cadeia = prompt_sugestao | llm | StrOutputParser()

#CRIANDO MEMÓRIA NO LLM
memoria = {}
sessao = "aula_langchain"
def historico_por_sessao(sessao: str):
    #SE NÃO EXISTIR MEMÓRIA, CRIA UMA NOVA SESSÃO
    if sessao not in memoria:
        #Cria uma sessão de armazenamento na nossa memória ram
        memoria[sessao] = InMemoryChatMessageHistory()
    return memoria[sessao]

lista_perguntas = [
    "Quero visitar a ilha bela, pode e sugerir um roteiro de 2 dias?", "Qual é a melhor época do ano para ir?"
]

#BASICAMENTE DIZ: RODE A CADEIA E PEGUE A MEMÓRIA/HISTÓRICO, CONFIGURAMOS OS PARÂMETROS COMO CONSULTA (MENSAGEM DO USUÁRIO) E HISTÓRICO
cadeia_com_memoria = RunnableWithMessageHistory(
    runnable=cadeia,
    get_session_history=historico_por_sessao,
    input_messages_key="query",
    history_messages_key="historico"
)

for pergunta in lista_perguntas:
    resposta = cadeia_com_memoria.invoke(
        {
            "query": pergunta
        },
        config={"session_id":sessao}
    )
    print("Usuário: ", pergunta)
    print("IA: ", resposta, "\n")