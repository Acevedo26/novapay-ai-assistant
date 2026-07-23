import os
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

# Cargar variables de entorno desde .env
load_dotenv()

# Configuración
PERSIST_DIR = "./chroma_db"
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

if not GROQ_API_KEY:
    print("Error: No se encontró GROQ_API_KEY en el archivo .env")
    exit(1)

# 1. Cargar el modelo de embeddings
print("Cargando modelo de embeddings...")
model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
embeddings = HuggingFaceEmbeddings(
    model_name=model_name,
    model_kwargs={"device": "cpu"}
) 

# 2. Cargar la base de datos vectorial
print("Cargando base de datos vectorial...")
if not os.path.exists(PERSIST_DIR):
    print("❌ Error: No se encontró la base de datos. Ejecuta 'ingest.py' primero.")
    exit(1)

vectorstore = Chroma(
    persist_directory=PERSIST_DIR,
    embedding_function=embeddings
)
print("✅ Base de datos cargada correctamente.")

# 3. Crear el retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 4. Inicializar el LLM de Groq
print(f"🤖 Conectando con Groq (modelo: {GROQ_MODEL})...")
llm = ChatGroq(
    api_key=GROQ_API_KEY,
    model_name=GROQ_MODEL,
    temperature=0.1,  # Baja temperatura = respuestas más precisas y menos creativas
    max_tokens=500    # Límite de tokens en la respuesta
)
print("✅ LLM conectado.")

# 5. Definir el prompt del sistema
system_prompt = """Eres un asistente experto de NovaPay, un banco digital.
Tu tarea es responder preguntas de los colaboradores basándote ÚNICAMENTE en el contexto proporcionado.

REGLAS ESTRICTAS:
1. Responde SOLO con información del contexto proporcionado.
2. Si la respuesta no está en el contexto, di claramente: "No encontré esta información en los documentos disponibles. Te recomiendo contactar al área correspondiente."
3. Cita la fuente de cada respuesta (nombre del archivo y categoría).
4. Sé claro, conciso y profesional.
5. Usa formato Markdown para mejorar la legibilidad.

CONTEXTO RECUPERADO:
{context}

PREGUNTA DEL USUARIO:
{question}

RESPUESTA:"""

prompt = ChatPromptTemplate.from_template(system_prompt)

# 6. Crear la cadena RAG completa
# Esta es la "tubería" que conecta: pregunta → recuperación → LLM → respuesta
chain = prompt | llm

# 7. Función para hacer preguntas
def preguntar(pregunta_usuario):
    """
    Realiza una búsqueda semántica y genera una respuesta con el LLM
    """
    print(f"\n{'='*70}")
    print(f"🔍 Pregunta: {pregunta_usuario}")
    print(f"{'='*70}")
    
    # 7.1 Recuperar fragmentos relevantes
    print("\n📄 Buscando documentos relevantes...")
    documentos_relevantes = retriever.invoke(pregunta_usuario)
    
    if not documentos_relevantes:
        print("❌ No se encontraron documentos relevantes.")
        return None
    
    # 7.2 Mostrar qué documentos encontró
    print(f"\n✅ Se encontraron {len(documentos_relevantes)} fragmentos relevantes:\n")
    for i, doc in enumerate(documentos_relevantes, 1):
        fuente = doc.metadata.get("source", "desconocido")
        categoria = doc.metadata.get("category", "General")
        print(f"  {i}. [{categoria}] {fuente}")
        print(f"     Preview: {doc.page_content[:80]}...")
    
    # 7.3 Preparar el contexto
    contexto = "\n\n---\n\n".join([doc.page_content for doc in documentos_relevantes])
    
    # 7.4 Invocar la cadena (recuperación + LLM)
    print("\n🤖 Generando respuesta con Groq...\n")
    
    try:
        respuesta = chain.invoke({
            "context": contexto,
            "question": pregunta_usuario
        })
        
        # 7.5 Mostrar la respuesta
        print(f"{'='*70}")
        print("💬 RESPUESTA DEL AGENTE:")
        print(f"{'='*70}")
        print(respuesta.content)
        print(f"{'='*70}\n")
        
        return respuesta.content
        
    except Exception as e:
        print(f"❌ Error al generar respuesta: {e}")
        return None

# 8. Interfaz de línea de comandos
if __name__ == "__main__":
    print("\n" + "="*70)
    print("🏦 CHATBOT NOVA-PAY - Asistente de Conocimiento Corporativo")
    print("   Powered by Groq + LangChain + ChromaDB")
    print("="*70)
    print("Escribe tus preguntas. Escribe 'salir' para terminar.\n")
    
    while True:
        pregunta = input("\n👤 Tú: ").strip()
        
        if pregunta.lower() in ['salir', 'exit', 'quit']:
            print("\n👋 ¡Hasta luego!")
            break
        
        if not pregunta:
            continue
        
        preguntar(pregunta)