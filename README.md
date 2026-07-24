# NexusAI — Asistente Corporativo NovaPay

<div align="center">

  ![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
  ![LangChain](https://img.shields.io/badge/LangChain-1.3.14-1C3C3C?style=for-the-badge&logo=langchain&logoColor=white)
  ![Groq](https://img.shields.io/badge/Groq-LLaMA%203.3%2070B-F55036?style=for-the-badge&logo=groq&logoColor=white)
  ![ChromaDB](https://img.shields.io/badge/ChromaDB-1.5.9-FF6B35?style=for-the-badge)
  ![Streamlit](https://img.shields.io/badge/Streamlit-1.45.1-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)

  <br/>

  > Sistema de Recuperación y Generación Aumentada (RAG) para consultas corporativas internas de **NovaPay**, un banco digital ficticio. Desarrollado como proyecto final del **Challenge Alura + Oracle ONE — Julio 2026**.

  <br/>

  **[ Ver Demo](#demo)** · **[ Ejecutar Localmente](#instalación-local)** · **[ Arquitectura](#arquitectura)**

</div>

---

## Descripción

**NexusAI** es un asistente de conocimiento corporativo que permite a los colaboradores de NovaPay consultar documentos internos de forma conversacional. El sistema utiliza **RAG (Retrieval-Augmented Generation)** para recuperar fragmentos relevantes de la base documental y generar respuestas precisas y citadas mediante un modelo de lenguaje de última generación.

### Capacidades principales

- **Búsqueda semántica** sobre documentos internos en múltiples formatos (PDF, DOCX, XLSX, MD, HTML, CSV, JSON)
- **Respuestas contextuales** generadas por LLaMA 3.3 70B vía Groq, con baja latencia
- **Citación de fuentes** en cada respuesta (nombre del documento y categoría)
- **Interfaz NexusAI** — tema oscuro con diseño glassmorphism, personaje 3D animado (Three.js) y paleta de colores púrpura
- **Modo estricto** — el agente solo responde con información disponible en los documentos

---

## Arquitectura

```mermaid
flowchart TD
    subgraph INGEST["Fase de Ingestión — ingest.py"]
        D[("/docs\nPDF · DOCX · XLSX\nMD · HTML · CSV · JSON")]
        S["Text Splitter\nChunkSize: 500 · Overlap: 50"]
        E["HuggingFace Embeddings\nparaphrase-multilingual-MiniLM-L12-v2"]
        V[("ChromaDB\nVector Store persistido")]
        D --> S --> E --> V
    end

    subgraph QUERY["Fase de Consulta — app.py"]
        U["Usuario"]
        UI["Streamlit UI\nNexusAI Theme"]
        R["Retriever\nTop-K: 3 fragmentos"]
        P["Prompt Template\nContexto + Pregunta"]
        LLM["Groq API\nLLaMA 3.3 70B Versatile"]
        ANS["Respuesta\n+ Fuentes citadas"]
    end

    U -->|pregunta| UI --> R
    V -->|búsqueda semántica| R
    R -->|fragmentos relevantes| P --> LLM --> ANS --> UI
```

### Flujo de datos

| Paso | Componente | Detalle |
|------|-----------|---------|
| 1 | **Carga de docs** | `DirectoryLoader` con múltiples parsers (PyPDF, Docx2txt, etc.) |
| 2 | **Chunking** | `RecursiveCharacterTextSplitter` — 500 tokens, overlap 50 |
| 3 | **Embeddings** | `paraphrase-multilingual-MiniLM-L12-v2` (soporte multilingüe) |
| 4 | **Vector Store** | ChromaDB persistido en `./chroma_db` |
| 5 | **Retrieval** | Búsqueda coseno — Top 3 fragmentos más relevantes |
| 6 | **Generación** | LLaMA 3.3 70B via Groq · temperatura 0.1 · max 500 tokens |
| 7 | **Respuesta** | Markdown formateado + fuentes del documento recuperado |

---

## Estructura del Proyecto

```
Sistema_RAG_Agente/
|
|-- app.py              # Interfaz Streamlit (NexusAI Theme)
|-- ingest.py           # Pipeline de ingestión de documentos
|-- chat.py             # Interfaz de línea de comandos (CLI)
|
|-- docs/               # Base documental de NovaPay
|   |-- onboarding.docx
|   |-- politica_seguridad.md
|   |-- politica_privacidad.md
|   |-- faq_transacciones.md
|   |-- tarifas.pdf
|   |-- productos.xlsx
|   |-- cajeros.csv
|   |-- soporte.html
|   `-- api_config.json
|
|-- chroma_db/          # Base de datos vectorial (auto-generada)
|-- requirements.txt
|-- .env                # Variables de entorno (no subir al repo)
|-- .gitignore
`-- README.md
```

---

## Instalación Local

### Prerrequisitos

- Python 3.10 o superior
- Cuenta gratuita en [Groq Console](https://console.groq.com) para obtener tu API Key

### 1. Clonar el repositorio

```bash
git clone https://github.com/tu-usuario/Sistema_RAG_Agente.git
cd Sistema_RAG_Agente
```

### 2. Crear entorno virtual e instalar dependencias

```bash
# Crear entorno virtual
python -m venv venv

# Activar (Windows)
venv\Scripts\activate

# Activar (macOS / Linux)
source venv/bin/activate

# Instalar dependencias
pip install -r requirements.txt
```

### 3. Configurar variables de entorno

Crea un archivo `.env` en la raíz del proyecto:

```env
GROQ_API_KEY=tu_api_key_aqui
GROQ_MODEL=llama-3.3-70b-versatile
```

> **Importante:** Nunca subas el archivo `.env` al repositorio. Ya está incluido en `.gitignore`.

### 4. Indexar los documentos

Procesa los documentos de la carpeta `/docs` para generar la base vectorial:

```bash
python ingest.py
```

Esto crea la carpeta `chroma_db/`. Solo necesitas ejecutarlo una vez (o al agregar nuevos documentos).

### 5. Ejecutar la aplicación

```bash
# Interfaz web (Streamlit)
python -m streamlit run app.py

# Alternativa: interfaz de línea de comandos
python chat.py
```

Abre tu navegador en: **http://localhost:8501**

---

## Demo

https://github.com/user-attachments/assets/2eadf33f-0777-46eb-8203-8424c9c82fc1

> **Deployment en la nube:** `https://novapay-ai-assistant-kgqsenygfwehnwu5wsf3rd.streamlit.app/`

---

## Casos de Prueba

Estas preguntas validan que el sistema RAG recupere correctamente la información de cada documento de la base documental.

### 1. Transacciones y Tarifas

**Documentos cubiertos:** `faq_transacciones.md` (Markdown), `tarifas.pdf` (PDF), `productos.xlsx` (Excel)

---

**Pregunta 1:** _"¿Cuánto tarda en llegar una transferencia a otro banco local?"_

> **Respuesta esperada:** Las transferencias a otros bancos locales pueden tardar entre 1 y 24 horas hábiles, dependiendo del banco receptor. Las transferencias entre cuentas NovaPay son inmediatas.
>
> **Fuente:** `faq_transacciones.md` — Categoría: Operacional / Soporte

---

**Pregunta 2:** _"¿Cuál es la comisión por hacer una transferencia internacional?"_

> **Respuesta esperada:** La comisión por transferencias internacionales es de $15.00 USD más el 1.5% del monto total de la transferencia. Los usuarios Premium tienen un 50% de descuento en esta comisión.
>
> **Fuente:** `tarifas.pdf` — Categoría: Financiero

---

**Pregunta 3:** _"¿Qué requisitos necesito para solicitar un préstamo hipotecario?"_

> **Respuesta esperada:** Para solicitar un préstamo hipotecario, el requisito principal es tener al menos 12 meses de antigüedad como cliente. El límite mensual es de $500,000 USD con una tasa del 8% anual.
>
> **Fuente:** `productos.xlsx` — Categoría: Financiero

---

### 2. Seguridad y Tecnología

**Documentos cubiertos:** `politica_seguridad.md` (Markdown), `api_config.json` (JSON)

---

**Pregunta 4:** _"¿Qué debo hacer si me roban el celular o detecto un cargo no autorizado?"_

> **Respuesta esperada:**
> 1. Bloquea tu tarjeta desde la app NovaPay (sección "Tarjetas" > "Bloquear").
> 2. Contacta al centro de seguridad 24/7 al +1-800-NOVA-SEC.
> 3. NovaPay cubre el 100% de las transacciones no autorizadas si se reportan dentro de las primeras 48 horas.
>
> **Fuente:** `politica_seguridad.md` — Categoría: Seguridad / IT

---

**Pregunta 5:** _"¿Cuál es el endpoint de la API para bloquear una tarjeta y qué protocolo de seguridad usa?"_

> **Respuesta esperada:** El endpoint para bloquear una tarjeta es `/cards/{card_id}/block`. La seguridad de la API utiliza encriptación AES-256, protocolo TLS 1.3 y autenticación mediante OAuth 2.0 + JWT.
>
> **Fuente:** `api_config.json` — Categoría: General / Técnico

---

### 3. Recursos Humanos y Onboarding

**Documentos cubiertos:** `onboarding.docx` (Word)

---

**Pregunta 6:** _"¿Cuántos días de vacaciones me corresponden si acabo de ingresar a la empresa?"_

> **Respuesta esperada:** Como nuevo empleado, te corresponden 15 días de vacaciones el primer año. Este beneficio aumenta 2 días por cada año adicional de antigüedad.
>
> **Fuente:** `onboarding.docx` — Categoría: Recursos Humanos

---

**Pregunta 7:** _"¿Cuál es el código de vestimenta en las oficinas centrales?"_

> **Respuesta esperada:** En las oficinas centrales el código de vestimenta es Business casual. Los días viernes el código es Casual, y para reuniones con clientes se requiere vestimenta Formal.
>
> **Fuente:** `onboarding.docx` — Categoría: Recursos Humanos

---

### 4. Soporte y Operaciones

**Documentos cubiertos:** `soporte.html` (HTML), `cajeros.csv` (CSV)

---

**Pregunta 8:** _"¿Cuál es el tiempo de respuesta si reporto un problema con una transacción?"_

> **Respuesta esperada:** Para problemas con transacciones, el tiempo de respuesta estimado es de 2 a 4 horas, y se clasifica con prioridad Alta.
>
> **Fuente:** `soporte.html` — Categoría: Soporte

---

**Pregunta 9:** _"¿Hay algún cajero de NovaPay en Monterrey y cuál es su horario?"_

> **Respuesta esperada:** Sí, hay un cajero ubicado en Av. Vasconcelos 300, Monterrey. Su horario de atención es de Lunes a Domingo de 6:00 AM a 11:00 PM.
>
> **Fuente:** `cajeros.csv` — Categoría: Operacional

---

## Tecnologías Utilizadas

| Categoría | Tecnología | Versión | Propósito |
|-----------|-----------|---------|-----------|
| **Framework IA** | LangChain | 1.3.14 | Orquestación de la cadena RAG |
| **LLM** | Groq · LLaMA 3.3 70B | — | Generación de respuestas |
| **Vector DB** | ChromaDB | 1.5.9 | Almacenamiento y búsqueda de embeddings |
| **Embeddings** | sentence-transformers | 3.3.1 | Representación semántica multilingüe |
| **UI** | Streamlit | 1.45.1 | Interfaz web |
| **3D / Animación** | Three.js | r128 | Personaje 3D animado en el sidebar |
| **Parsers** | PyPDF · python-docx · openpyxl · BeautifulSoup4 | — | Soporte multi-formato de documentos |
| **Configuración** | python-dotenv | 1.0.1 | Gestión de variables de entorno |

### Base Documental

| Categoría | Documentos |
|-----------|-----------|
| **Legal / Cumplimiento** | `politica_privacidad.md`, `tarifas.pdf` |
| **Operacional / Soporte** | `faq_transacciones.md`, `soporte.html`, `cajeros.csv` |
| **Seguridad / IT** | `politica_seguridad.md`, `api_config.json` |
| **Recursos Humanos** | `onboarding.docx` |
| **Productos** | `productos.xlsx` |

---

## Interfaz NexusAI

| Característica | Detalle |
|---------------|---------| 
| **Tema** | Dark mode · `#0a0a0f` · acentos púrpura `#6c5ce7` |
| **Personaje 3D** | Blob animado con Three.js — parpadeo, respiración, flotación |
| **Fondo** | Orbs animados con gradientes radiales difusos |
| **Chat bubbles** | Glassmorphism (agente) · Gradiente púrpura (usuario) |
| **Estado** | Indicador "En línea" con animación de pulso |
| **Fuentes** | Cada respuesta cita el documento y categoría consultados |

---

## Autor

<div align="center">

**Jose Andres Acevedo**

Desarrollado para el **Challenge Alura + Oracle ONE — Julio 2026**

</div>

---

<div align="center">
  <sub>Construido con LangChain · Groq · ChromaDB · Streamlit</sub>
</div>
