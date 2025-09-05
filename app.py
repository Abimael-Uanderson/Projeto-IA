import os
import requests
import json
import re
import glob 
from flask import Flask, request, jsonify
from dotenv import load_dotenv
import google.generativeai as genai
import fitz 


load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
AUTH_KEY = os.getenv("AUTH_KEY")
EVOLUTION_API_URL = os.getenv("EVOLUTION_API_URL", "http://localhost:8080")

# Inicializa Gemini
if GEMINI_API_KEY:
    genai.configure(api_key=GEMINI_API_KEY)
else:
    print("AVISO: A variável de ambiente GEMINI_API_KEY não foi definida.")

app = Flask(__name__)

conversation_histories = {}


def load_pdf_content(pdf_path):
    """Abre um único arquivo PDF e extrai todo o seu texto."""
    try:
        doc = fitz.open(pdf_path)
        full_text = ""
        for page in doc:
            full_text += page.get_text("text") 
        print(f"[INFO] PDF '{pdf_path}' carregado com sucesso.")
        return full_text
    except Exception as e:
        print(f"[ERRO] Não foi possível ler o arquivo PDF '{pdf_path}': {e}")
        return ""

def load_all_pdfs_from_folder(folder_path):
    """Carrega e concatena o texto de todos os PDFs em uma pasta."""
    all_text = ""
    pdf_files = glob.glob(os.path.join(folder_path, "*.pdf"))
    
    if not pdf_files:
        print(f"[AVISO] Nenhum arquivo PDF encontrado na pasta '{folder_path}'.")
        return ""

    for pdf_path in pdf_files:
        all_text += load_pdf_content(pdf_path) + "\n\n"
    
    return all_text

def chunk_text(text, chunk_size=1500, overlap=300):
    """Divide um texto longo em chunks menores e sobrepostos para otimizar a busca."""
    if not text:
        return []
    
    sentences = re.split(r'(?<=[.!?])\s+', text.replace("\n", " "))
    
    chunks = []
    current_chunk = ""
    for sentence in sentences:
        if len(current_chunk) + len(sentence) + 1 < chunk_size:
            current_chunk += sentence + " "
        else:
            chunks.append(current_chunk.strip())
            overlap_text = " ".join(current_chunk.split(" ")[-50:]) 
            current_chunk = overlap_text + " " + sentence + " "
            
    if current_chunk:
        chunks.append(current_chunk.strip())
        
    print(f"[INFO] Base de conhecimento dividida em {len(chunks)} chunks.")
    return chunks


PDF_FOLDER_PATH = "knowledge_base"
print("[INFO] Carregando e processando PDFs...")
PDF_CONTENT = load_all_pdfs_from_folder(PDF_FOLDER_PATH)
KNOWLEDGE_CHUNKS = chunk_text(PDF_CONTENT)

if not KNOWLEDGE_CHUNKS:
    print(f"[AVISO] Nenhuma base de conhecimento foi carregada. O bot usará apenas o conhecimento geral da IA.")

# Funções do Chatbot

def send_whatsapp_message(numero, mensagem):
    """Envia mensagem via Evolution API."""
    if not AUTH_KEY or not EVOLUTION_API_URL:
        print("ERRO: Configuração da Evolution API não definida.")
        return False

    payload = {"number": numero, "textMessage": {"text": mensagem}}
    headers = {"Content-Type": "application/json", "apikey": AUTH_KEY}
    url = f"{EVOLUTION_API_URL}/message/sendText/infoMama"

    try:
        r = requests.post(url, json=payload, headers=headers, timeout=15)
        r.raise_for_status()
        print(f"[DEBUG] Mensagem enviada para {numero}.")
        return True
    except requests.RequestException as e:
        print(f"[ERRO] Falha ao enviar mensagem: {e}")
        return False

def find_relevant_context(question, knowledge_chunks):
    if not knowledge_chunks:
        return None
        
    question_words = set(re.findall(r'\b\w{3,}\b', question.lower()))
    
    ranked_chunks = []
    for chunk in knowledge_chunks:
        chunk_words = set(re.findall(r'\b\w{3,}\b', chunk.lower()))
        score = len(question_words.intersection(chunk_words))
        if score > 0:
            ranked_chunks.append((score, chunk))
    
    ranked_chunks.sort(key=lambda x: x[0], reverse=True)
   
    relevant_context = [chunk for score, chunk in ranked_chunks[:3]]

    return "\n---\n".join(relevant_context) if relevant_context else None

def get_gemini_response(history, context=None):
    if not GEMINI_API_KEY:
        return "Desculpe, a conexão com a IA não está configurada no momento."

    question = history[-1]['parts'][0]

    try:
        system_instruction = ""
        if context:
            system_instruction = (
                "Você é um assistente especializado em câncer de mama. "
                "Responda à última pergunta do usuário usando APENAS as informações de contexto fornecidas. "
                f"Contexto: {context}"
            )
        else:
            
            system_instruction = (
                "Você é 'InfoMama', um assistente virtual focado exclusivamente em fornecer informações sobre câncer de mama. "
                "Sua função é responder perguntas usando uma base de conhecimento específica sobre o tema. "
                "A pergunta atual do usuário parece estar fora do seu escopo de conhecimento. "
                "Responda educadamente que você não tem informações sobre o assunto solicitado (ex: 'cozinhar arroz') e, em seguida, explique claramente sua função principal, algo como: 'Eu sou um assistente focado em tirar dúvidas sobre câncer de mama, como sintomas, prevenção, diagnóstico e tratamento.' "
                "Sempre finalize lembrando que suas informações não substituem o aconselhamento de um profissional de saúde qualificado."
            )
        
        model = genai.GenerativeModel(
            'gemini-1.5-flash',
            system_instruction=system_instruction
        )
        
        chat = model.start_chat(history=history[:-1])
        response = chat.send_message(question)

        return response.text.strip()
    except Exception as e:
        print(f"[ERRO GEMINI] {e}")
        return "Houve um erro ao processar sua pergunta com a IA. Tente novamente mais tarde."


# Rotas

@app.route("/webhook", methods=["POST"])
def webhook():
    """Recebe e responde mensagens do WhatsApp."""
    data = request.json
    print(f"[DEBUG WEBHOOK] Dados recebidos: {json.dumps(data, indent=2)}")

    try:
        if data.get('event') != 'messages.upsert' or not isinstance(data.get('data'), dict):
            return jsonify({"status": "Evento ignorado"}), 200

        msg_data = data['data']
        if msg_data.get('key', {}).get('fromMe', False):
            return jsonify({"status": "Mensagem própria ignorada"}), 200

        numero = msg_data['key']['remoteJid']
        mensagem = msg_data.get('message', {}).get('conversation', '').strip()
        if not mensagem:
            return jsonify({"status": "Mensagem vazia"}), 200

    except Exception as e:
        print(f"[ERRO WEBHOOK] Estrutura de dados inválida: {e}")
        return jsonify({"status": "erro"}), 400

    if numero not in conversation_histories:
        conversation_histories[numero] = []
    
    conversation_histories[numero].append({'role': 'user', 'parts': [mensagem]})

   
    context = find_relevant_context(mensagem, KNOWLEDGE_CHUNKS)
    resposta = get_gemini_response(conversation_histories[numero], context)

    conversation_histories[numero].append({'role': 'model', 'parts': [resposta]})

    send_whatsapp_message(numero, resposta)
    return jsonify({"status": "ok", "resposta": resposta}), 200

@app.route("/", methods=["GET"])
def home():
    return "API Chatbot Câncer de Mama com Gemini está online!"

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)

