from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import base64
import requests
from huggingface_hub import InferenceClient
import os

app = FastAPI()


HF_TOKEN = os.getenv("HF_TOKEN") 
client = InferenceClient(provider="novita", api_key=HF_TOKEN)
API_PRODUTOS = "https://pidiri-backend.onrender.com/produtos"



def extrair_lista_compras(imagem_bytes: bytes):
    imagem_base64 = base64.b64encode(imagem_bytes).decode("utf-8")

    completion = client.chat.completions.create(
        model="zai-org/GLM-4.5V",
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": (
                            "Transcreva APENAS os itens da lista de compras. "
                            "O resultado deve ser uma lista simples, com um item por linha, "
                            "SEM numeração, símbolos, ou qualquer texto que não seja parte dos itens da compra."
                        ),
                    },
                    {"type": "image_url", "image_url": {"url": imagem_base64}},
                ],
            }
        ],
    )

    result = completion.choices[0].message
    lista_produtos = [item.strip() for item in result.content.split("\n") if item.strip()]
    return lista_produtos


# função para comprar as listas

def buscar_produtos_api(lista_produtos):
    headers = {"Content-Type": "application/json"}
    resposta = requests.get(API_PRODUTOS, headers=headers)

    encontrados = []
    nao_encontrados = []

    for item in resposta.json():
        nome = item["nome"]
        if nome in lista_produtos:
            encontrados.append(nome)
        else:
            nao_encontrados.append(nome)

    return {"encontrados": encontrados, "nao_encontrados": nao_encontrados}



@app.post("/upload/")
async def upload_imagem(file: UploadFile = File(...)):
    imagem_bytes = await file.read()

    try:
        lista = extrair_lista_compras(imagem_bytes)
        resultado = buscar_produtos_api(lista)

        return JSONResponse(
            {
                "lista_detectada": lista,
                "produtos_encontrados": resultado["encontrados"],
                "produtos_nao_encontrados": resultado["nao_encontrados"],
            }
        )

    except Exception as e:
        return JSONResponse({"erro": str(e)}, status_code=500)
