import os
import sys
__import__('pysqlite3')
sys.modules['sqlite3'] = sys.modules.pop('pysqlite3')

import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq

#  ENV 
load_dotenv()
PERSIST_DIR = os.path.expanduser("~/.chroma_db")
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL   = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")

#  PAGE CONFIG 
st.set_page_config(
    page_title="NexusAI — Asistente NovaPay",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)

# 
#  NEXUSAI DESIGN SYSTEM — CSS INJECTION
NEXUS_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/*  ROOT VARIABLES  */
:root {
    --bg-primary:      #0a0a0f;
    --bg-secondary:    #12121a;
    --bg-tertiary:     #1a1a2e;
    --accent-primary:  #6c5ce7;
    --accent-light:    #7c6cf0;
    --accent-secondary:#a29bfe;
    --accent-cyan:     #4fc3f7;
    --text-primary:    #f0f0f5;
    --text-secondary:  #8888a0;
    --text-muted:      #555570;
    --border-subtle:   rgba(255,255,255,0.06);
    --success:         #00b894;
    --glow:            0 0 30px rgba(108,92,231,0.2);
}

/*  GLOBAL  */
html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}
.stApp {
    background: var(--bg-primary) !important;
    color: var(--text-primary) !important;
}

/*  HIDE STREAMLIT DEFAULT CHROME  */
[data-testid="stHeader"]      { display: none !important; }
[data-testid="stDecoration"]  { display: none !important; }
#MainMenu, footer             { visibility: hidden !important; }

/*  AMBIENT ORB ANIMATIONS  */
@keyframes floatOrb {
    0%,100% { transform: translate(0,0) scale(1); }
    33%     { transform: translate(22px,-22px) scale(1.06); }
    66%     { transform: translate(-14px,14px) scale(0.94); }
}

.nexus-orb {
    position: fixed;
    border-radius: 50%;
    filter: blur(80px);
    pointer-events: none;
    z-index: 0;
}
.nexus-orb-1 {
    width: 480px; height: 480px;
    background: radial-gradient(circle, rgba(108,92,231,0.18), transparent 70%);
    top: -160px; right: -160px;
    animation: floatOrb 11s ease-in-out infinite;
}
.nexus-orb-2 {
    width: 360px; height: 360px;
    background: radial-gradient(circle, rgba(162,155,254,0.10), transparent 70%);
    bottom: -110px; left: -110px;
    animation: floatOrb 15s ease-in-out infinite reverse;
}
.nexus-orb-3 {
    width: 260px; height: 260px;
    background: radial-gradient(circle, rgba(79,195,247,0.07), transparent 70%);
    top: 40%; left: 38%;
    animation: floatOrb 19s ease-in-out infinite 5s;
}

.block-container {
    padding-top: 0 !important;
    padding-bottom: 1rem !important;
    max-width: 880px !important;
}

[data-testid="stSidebar"] {
    background: rgba(10,10,18,0.97) !important;
    border-right: 1px solid rgba(108,92,231,0.14) !important;
    backdrop-filter: blur(24px) !important;
}
[data-testid="stSidebar"] > div {
    background: transparent !important;
}
[data-testid="stSidebar"] * {
    color: var(--text-primary) !important;
}
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: var(--accent-secondary) !important;
    font-weight: 600 !important;
}
[data-testid="stSidebar"] .stMarkdown p {
    color: var(--text-secondary) !important;
    font-size: 0.86rem !important;
    line-height: 1.65 !important;
}
[data-testid="stSidebar"] hr {
    border-color: rgba(255,255,255,0.07) !important;
    margin: 14px 0 !important;
}
[data-testid="stSidebar"] .stButton > button {
    width: 100% !important;
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.09) !important;
    border-radius: 12px !important;
    color: var(--accent-secondary) !important;
    font-family: 'Inter', sans-serif !important;
    font-weight: 500 !important;
    font-size: 0.88rem !important;
    padding: 10px 16px !important;
    transition: all 0.3s ease !important;
    letter-spacing: 0.01em !important;
}
[data-testid="stSidebar"] .stButton > button:hover {
    background: rgba(108,92,231,0.12) !important;
    border-color: rgba(108,92,231,0.45) !important;
    color: #fff !important;
    box-shadow: 0 0 18px rgba(108,92,231,0.22) !important;
    transform: translateY(-1px) !important;
}

@keyframes msgSlideIn {
    from { opacity: 0; transform: translateY(12px) scale(0.97); }
    to   { opacity: 1; transform: translateY(0) scale(1); }
}

[data-testid="stChatMessage"] {
    background: transparent !important;
    border: none !important;
    padding: 0.3rem 0 !important;
    animation: msgSlideIn 0.35s cubic-bezier(0.4,0,0.2,1) both;
}

/* Assistant bubble */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"])
    [data-testid="stMarkdownContainer"] > div {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.09) !important;
    border-radius: 4px 20px 20px 20px !important;
    padding: 14px 18px !important;
    backdrop-filter: blur(12px) !important;
    box-shadow: 0 4px 20px rgba(0,0,0,0.25) !important;
    color: var(--text-primary) !important;
}

/* User bubble */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"])
    [data-testid="stMarkdownContainer"] > div {
    background: linear-gradient(135deg, var(--accent-primary), var(--accent-light)) !important;
    border-radius: 20px 4px 20px 20px !important;
    padding: 14px 18px !important;
    color: #fff !important;
    box-shadow: 0 4px 22px rgba(108,92,231,0.38) !important;
}

[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li,
[data-testid="stChatMessage"] td {
    color: var(--text-primary) !important;
    line-height: 1.65 !important;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) p {
    color: #fff !important;
}

/* Avatars */
[data-testid="stChatMessageAvatarAssistant"] {
    background: linear-gradient(135deg, #4fc3f7, #6c5ce7, #a29bfe) !important;
    border-radius: 50% !important;
    box-shadow: 0 0 18px rgba(108,92,231,0.45) !important;
}
[data-testid="stChatMessageAvatarUser"] {
    background: rgba(26,26,46,0.9) !important;
    border: 1px solid rgba(108,92,231,0.30) !important;
    border-radius: 50% !important;
}

[data-testid="stBottom"] {
    background: rgba(10,10,15,0.92) !important;
    backdrop-filter: blur(22px) !important;
    border-top: 1px solid var(--border-subtle) !important;
    padding: 10px 20px 16px !important;
}

[data-testid="stChatInput"] {
    background: rgba(22,22,40,0.85) !important;
    border: 1px solid rgba(255,255,255,0.10) !important;
    border-radius: 28px !important;
    overflow: hidden !important;
    transition: border-color 0.3s, box-shadow 0.3s !important;
}
[data-testid="stChatInput"]:focus-within {
    border-color: rgba(108,92,231,0.60) !important;
    box-shadow: 0 0 22px rgba(108,92,231,0.20) !important;
}
[data-testid="stChatInput"] textarea {
    background: transparent !important;
    color: var(--text-primary) !important;
    font-family: 'Inter', sans-serif !important;
    font-size: 0.94rem !important;
}
[data-testid="stChatInput"] textarea::placeholder {
    color: var(--text-muted) !important;
}
[data-testid="stChatInput"] button {
    background: linear-gradient(135deg, var(--accent-primary), var(--accent-light)) !important;
    border: none !important;
    border-radius: 50% !important;
    color: #fff !important;
    box-shadow: 0 0 18px rgba(108,92,231,0.45) !important;
    transition: box-shadow 0.3s, transform 0.2s !important;
}
[data-testid="stChatInput"] button:hover {
    box-shadow: 0 0 28px rgba(108,92,231,0.65) !important;
    transform: scale(1.06) !important;
}

.stSpinner > div {
    border-top-color: var(--accent-primary) !important;
}

[data-testid="stAlert"] {
    background: rgba(108,92,231,0.08) !important;
    border: 1px solid rgba(108,92,231,0.28) !important;
    border-radius: 12px !important;
    color: var(--text-primary) !important;
}

.stSuccess {
    background: rgba(0,184,148,0.08) !important;
    border: 1px solid rgba(0,184,148,0.28) !important;
    border-radius: 10px !important;
    color: var(--success) !important;
}
.stWarning {
    background: rgba(253,203,110,0.08) !important;
    border: 1px solid rgba(253,203,110,0.28) !important;
    border-radius: 10px !important;
}

[data-testid="column"] .stButton > button {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(255,255,255,0.09) !important;
    border-radius: 50% !important;
    width: 40px !important; height: 40px !important;
    padding: 2px !important;
    font-size: 1.1rem !important;
    color: var(--text-primary) !important;
    transition: all 0.25s ease !important;
}
[data-testid="column"] .stButton > button:hover {
    background: rgba(108,92,231,0.15) !important;
    border-color: rgba(108,92,231,0.45) !important;
    transform: scale(1.08) !important;
}

.stMarkdown h1, .stMarkdown h2, .stMarkdown h3 {
    color: var(--accent-secondary) !important;
}
.stMarkdown strong { color: #d0cfff !important; }
.stMarkdown code {
    background: rgba(108,92,231,0.15) !important;
    color: var(--accent-secondary) !important;
    border-radius: 5px !important;
    padding: 2px 7px !important;
    font-size: 0.9em !important;
}
.stMarkdown pre {
    background: rgba(22,22,40,0.85) !important;
    border: 1px solid var(--border-subtle) !important;
    border-radius: 12px !important;
}
.stMarkdown a { color: var(--accent-secondary) !important; }

hr {
    border-color: rgba(255,255,255,0.07) !important;
    margin: 10px 0 !important;
}

 
::-webkit-scrollbar            { width: 5px; height: 5px; }
::-webkit-scrollbar-track      { background: transparent; }
::-webkit-scrollbar-thumb      { background: rgba(108,92,231,0.3); border-radius: 4px; }
::-webkit-scrollbar-thumb:hover{ background: rgba(108,92,231,0.55); }

</style>
"""

# Three.js Blob Character 
CHARACTER_HTML = """
<!DOCTYPE html>
<html>
<head>
<meta charset="UTF-8">
<style>
* { margin:0; padding:0; box-sizing:border-box; }
html, body { background: transparent; overflow: hidden; height: 200px; display:flex; align-items:center; justify-content:center; }
canvas { display: block; }
</style>
</head>
<body>
<script src="https://cdnjs.cloudflare.com/ajax/libs/three.js/r128/three.min.js"></script>
<script>
const W = 200, H = 200;
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(40, W/H, 0.1, 100);
camera.position.z = 4;
const renderer = new THREE.WebGLRenderer({ alpha: true, antialias: true });
renderer.setSize(W, H);
renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
document.body.appendChild(renderer.domElement);

// Shaders 
const vShader = `
  varying vec3 vNormal; varying vec2 vUv; uniform float uTime; uniform float uBreath;
  void main() {
    vUv = uv; vNormal = normalize(normalMatrix * normal);
    vec3 pos = position;
    float b = sin(uTime * 1.5) * 0.02 * uBreath;
    pos += normal * b;
    gl_Position = projectionMatrix * modelViewMatrix * vec4(pos,1.0);
  }
`;
const fShader = `
  varying vec3 vNormal; varying vec2 vUv; uniform float uTime;
  void main() {
    vec3 cyan   = vec3(0.31,0.76,0.97);
    vec3 blue   = vec3(0.42,0.36,0.91);
    vec3 purple = vec3(0.64,0.61,0.99);
    vec3 light  = vec3(0.55,0.85,0.95);
    vec3 col = mix(cyan, blue, vUv.x*0.7 + vNormal.x*0.3);
    col = mix(col, purple, (vUv.y*0.6 + vNormal.y*0.4)*0.6);
    float hi = pow(max(0.0, dot(vNormal, normalize(vec3(0.5,0.8,0.6)))), 2.0);
    col += light * hi * 0.4;
    gl_FragColor = vec4(col, 1.0);
  }
`;

// Body 
const SZ = 1.1;
const bodyGeo = new THREE.SphereGeometry(SZ, 64, 64);
const bodyPos = bodyGeo.attributes.position;
for (let i=0; i<bodyPos.count; i++) bodyPos.setY(i, bodyPos.getY(i)*0.95);
bodyGeo.computeVertexNormals();

const bodyMat = new THREE.ShaderMaterial({
  vertexShader: vShader, fragmentShader: fShader,
  uniforms: { uTime:{value:0}, uBreath:{value:1.0} }
});
const body = new THREE.Mesh(bodyGeo, bodyMat);
scene.add(body);

// Glow shell
const glowMat = new THREE.ShaderMaterial({
  vertexShader: `varying vec3 vN; void main(){ vN=normalize(normalMatrix*normal); gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.0); }`,
  fragmentShader: `varying vec3 vN; void main(){ float i=pow(0.65-dot(vN,vec3(0,0,1)),2.5); gl_FragColor=vec4(0.42,0.36,0.91,i*0.4); }`,
  transparent:true, blending:THREE.AdditiveBlending, side:THREE.BackSide, depthWrite:false
});
scene.add(new THREE.Mesh(new THREE.SphereGeometry(SZ*1.15,32,32), glowMat));

// Eye
const eyeGeo = new THREE.SphereGeometry(SZ*0.12, 16, 16);
const ep = eyeGeo.attributes.position;
for (let i=0; i<ep.count; i++) ep.setY(i, ep.getY(i)*1.6);
eyeGeo.computeVertexNormals();

const eyeMat  = new THREE.MeshBasicMaterial({ color:0xffffff });
const glowMat2 = new THREE.MeshBasicMaterial({ color:0xffffff, transparent:true, opacity:0.3, blending:THREE.AdditiveBlending, depthWrite:false });

const leftEye  = new THREE.Mesh(eyeGeo, eyeMat);
const rightEye = new THREE.Mesh(eyeGeo, eyeMat);
leftEye.position.set(-SZ*0.28, SZ*0.08, SZ*0.83);
rightEye.position.set( SZ*0.28, SZ*0.08, SZ*0.83);
scene.add(leftEye); scene.add(rightEye);

const lgGeo = new THREE.SphereGeometry(SZ*0.18,16,16);
const leftGlow  = new THREE.Mesh(lgGeo, glowMat2);
const rightGlow = new THREE.Mesh(lgGeo, glowMat2);
leftGlow.position.copy(leftEye.position);
rightGlow.position.copy(rightEye.position);
scene.add(leftGlow); scene.add(rightGlow);

// Animation
let t = 0;
(function loop(){
  requestAnimationFrame(loop);
  t += 0.016;
  body.position.y = Math.sin(t*1.2)*0.08;
  body.rotation.y = Math.sin(t*0.5)*0.08;
  const s = 1 + Math.sin(t*1.5)*0.015;
  body.scale.set(s,s,s);
  const blink = Math.sin(t*0.75) > 0.96 ? 0.1 : 1;
  leftEye.scale.y = blink; rightEye.scale.y = blink;
  bodyMat.uniforms.uTime.value = t;
  renderer.render(scene, camera);
})();
</script>
</body>
</html>
"""

#  HELPER FUNCTIONS
def render_sources(fuentes: list) -> None:
    """Renders sources as pure Markdown — no unsafe HTML needed."""
    if not fuentes:
        return
    lines = ["\n---", "**📚 Fuentes**"]
    for f in fuentes:
        nombre    = os.path.basename(f.get("archivo", "Desconocido"))
        categoria = f.get("categoria", "General")
        lines.append(f"`{nombre}` · *{categoria}*")
    st.markdown("\n\n".join(lines))

def nexus_header() -> str:
    """Returns the custom NexusAI chat header HTML."""
    return """
    <div style="display:flex;align-items:center;gap:14px;
                padding:18px 6px 16px;
                border-bottom:1px solid rgba(255,255,255,0.06);
                margin-bottom:4px;">
        <!-- Logo icon -->
        <div style="width:44px;height:44px;flex-shrink:0;
                    background:linear-gradient(135deg,#4fc3f7,#6c5ce7,#a29bfe);
                    border-radius:13px;display:flex;align-items:center;
                    justify-content:center;font-size:1.3rem;
                    box-shadow:0 0 22px rgba(108,92,231,0.35);">✨</div>
        <!-- Title block -->
        <div style="flex:1;min-width:0;">
            <div style="font-size:1.45rem;font-weight:700;line-height:1.1;
                        background:linear-gradient(135deg,#f0f0f5,#a29bfe);
                        -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                        background-clip:text;">NexusAI</div>
            <div style="font-size:0.77rem;color:#8888a0;margin-top:2px;">
                Asistente Corporativo · NovaPay
            </div>
        </div>
        <!-- Status pill -->
        <div style="display:flex;align-items:center;gap:7px;
                    padding:6px 14px;
                    background:rgba(0,184,148,0.08);
                    border:1px solid rgba(0,184,148,0.22);
                    border-radius:20px;flex-shrink:0;">
            <div style="width:7px;height:7px;background:#00b894;border-radius:50%;
                        box-shadow:0 0 8px rgba(0,184,148,0.6);
                        animation:pulse 2s ease-in-out infinite;"></div>
            <span style="color:#00b894;font-size:0.78rem;font-weight:600;">En línea</span>
        </div>
    </div>
    <style>
        @keyframes pulse {
            0%,100% { opacity:1; transform:scale(1); }
            50%      { opacity:0.6; transform:scale(0.85); }
        }
    </style>
    """

#  RENDER CSS + AMBIENT ORBS
st.markdown(NEXUS_CSS, unsafe_allow_html=True)

st.markdown("""
<div style="position:fixed;top:0;left:0;width:100%;height:100%;pointer-events:none;z-index:0;">
    <div class="nexus-orb nexus-orb-1"></div>
    <div class="nexus-orb nexus-orb-2"></div>
    <div class="nexus-orb nexus-orb-3"></div>
</div>
""", unsafe_allow_html=True)

#  SESSION STATE
if "messages" not in st.session_state:
    st.session_state.messages = []

#  LOAD MODELS (cached)
if "vectorstore" not in st.session_state:
    with st.spinner("Cargando modelo de embeddings..."):
        embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
            model_kwargs={"device": "cpu"},
        )
    with st.spinner("Cargando base de datos vectorial..."):
        if not os.path.exists(PERSIST_DIR):
            st.info("Creando base de datos vectorial por primera vez (esto tomará un minuto)...")
            from ingest import main as run_ingestion
            run_ingestion()
            st.success("¡Base de datos creada exitosamente!")
            
        vectorstore = Chroma(
            persist_directory=PERSIST_DIR,
            embedding_function=embeddings,
        )
    st.session_state.vectorstore = vectorstore
    st.session_state.embeddings  = embeddings

if "llm" not in st.session_state:
    if not GROQ_API_KEY:
        st.error("No se encontró GROQ_API_KEY en el archivo .env")
        st.stop()
    with st.spinner(f"Conectando con Groq ({GROQ_MODEL})..."):
        llm = ChatGroq(
            api_key=GROQ_API_KEY,
            model_name=GROQ_MODEL,
            temperature=0.1,
            max_tokens=500,
        )
    st.session_state.llm = llm

retriever = st.session_state.vectorstore.as_retriever(search_kwargs={"k": 3})

SYSTEM_PROMPT = """Eres un asistente experto de NovaPay, un banco digital.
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

prompt = ChatPromptTemplate.from_template(SYSTEM_PROMPT)
chain  = prompt | st.session_state.llm



#  SIDEBAR
with st.sidebar:
    # 3D Character 
    components.html(CHARACTER_HTML, height=210, scrolling=False)

    st.markdown("<hr>", unsafe_allow_html=True)

    # Info section 
    st.markdown("""
### Información

**NexusAI** es un sistema RAG *(Retrieval-Augmented Generation)* que responde preguntas basándose en documentos internos de NovaPay.

**Tecnologías:**
- LangChain + ChromaDB
- Groq · LLaMA 3.3 70B
- HuggingFace Embeddings
- Streamlit

**Categorías:**
- Legal / Cumplimiento
- Operacional / Soporte
- Seguridad / IT
""")

    st.markdown("<hr>", unsafe_allow_html=True)

    if st.button("Limpiar historial de chat"):
        st.session_state.messages = []
        st.rerun()

    st.markdown("""
<div style="margin-top:16px;text-align:center;">
    <div style="color:#555570;font-size:0.74rem;line-height:1.7;">
        Challenge Alura + Oracle ONE<br>
        <span style="color:#a29bfe;">Julio 2026</span>
    </div>
</div>
""", unsafe_allow_html=True)


#  MAIN CHAT 
# Custom header
st.markdown(nexus_header(), unsafe_allow_html=True)

# Message history
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            render_sources(msg["sources"])

# RAG processing
def process_question(question: str):
    """Retrieves relevant docs and generates an LLM response."""
    docs = retriever.invoke(question)
    if not docs:
        return "No se encontraron documentos relevantes.", []

    context  = "\n\n---\n\n".join(d.page_content for d in docs)
    response = chain.invoke({"context": context, "question": question})

    sources = [
        {
            "archivo":   d.metadata.get("source", "desconocido"),
            "categoria": d.metadata.get("category", "General"),
        }
        for d in docs
    ]
    return response.content, sources

# Input 
if question := st.chat_input("Escribe tu pregunta sobre NovaPay..."):

    # User message
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    # Assistant response
    with st.chat_message("assistant"):
        with st.spinner("Analizando documentos..."):
            respuesta, fuentes = process_question(question)

        st.markdown(respuesta)

        if fuentes:
            render_sources(fuentes)

        # Feedback buttons
        col1, col2, col_space = st.columns([1, 1, 10])
        with col1:
            if st.button("👍", key=f"up_{len(st.session_state.messages)}"):
                st.success("¡Gracias por tu feedback!")
        with col2:
            if st.button("👎", key=f"down_{len(st.session_state.messages)}"):
                st.warning("Lamentamos que no haya sido útil.")

    st.session_state.messages.append({
        "role":    "assistant",
        "content": respuesta,
        "sources": fuentes,
    })