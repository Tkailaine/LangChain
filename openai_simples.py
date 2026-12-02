import os
from openai import OpenAI 
from dotenv import load_dotenv

#Carrega as variáveis de ambiente
load_dotenv()

numero_de_dias = 7
qtd_familia = 4
qtd_crianca = 1
atividade = "praia"
destino = "Ilha Bela São Paulo"

#PROMPT PARA LLM
prompt = f"Crie um roteiro de viagem para {destino} de {numero_de_dias} dias para uma família de {qtd_familia} pessoas, sendo {qtd_crianca} criança(s), que gostam de {atividade}."

#CHAVE API .ENV
cliente = OpenAI(api_key=os.getenv("CHAVE_API_KEY_OPENAI"))


#Criando agente de IA e configurando o prompt
resposta = cliente.chat.completions.create(
    model="gpt-5.4",
    messages=[
        {"role": "system", "content":"You are a helpfull assitant"},
        {"role": "user", "content": prompt}
    ]
)

#pega o roteiro da viagem
roteiro_viagem = resposta.choices[0].message.content
print(roteiro_viagem)