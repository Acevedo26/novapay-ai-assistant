import os
import json
import pandas as pd
from pathlib import Path
from langchain_community.document_loaders import (
    DirectoryLoader,
    TextLoader,
    PyPDFLoader,
    Docx2txtLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.documents import Document

# Configuración
DOCS_DIR = "./docs"
PERSIST_DIR = os.path.expanduser("~/.chroma_db")

def load_documents():
    """
    Carga documentos de múltiples formatos
    """
    all_documents = []
    
    print("##Cargando documentos desde la carpeta 'docs'...")
    
    # 1. Markdown y TXT
    md_loader = DirectoryLoader(DOCS_DIR, glob="**/*.md", loader_cls=TextLoader)
    txt_loader = DirectoryLoader(DOCS_DIR, glob="**/*.txt", loader_cls=TextLoader)
    all_documents.extend(md_loader.load())
    all_documents.extend(txt_loader.load())
    
    # 2. PDF
    pdf_loader = DirectoryLoader(DOCS_DIR, glob="**/*.pdf", loader_cls=PyPDFLoader)
    all_documents.extend(pdf_loader.load())
    
    # 3. Word (DOCX)
    docx_loader = DirectoryLoader(DOCS_DIR, glob="**/*.docx", loader_cls=Docx2txtLoader)
    all_documents.extend(docx_loader.load())
    
    # 4. Excel (XLSX) con pandas
    xlsx_files = list(Path(DOCS_DIR).glob("**/*.xlsx"))
    for xlsx_file in xlsx_files:
        xl = pd.ExcelFile(xlsx_file)
        for sheet in xl.sheet_names:
            df = xl.parse(sheet)
            for index, row in df.iterrows():
                text = " | ".join([f"{col}: {val}" for col, val in row.items()])
                doc = Document(
                    page_content=text,
                    metadata={"source": xlsx_file.name, "sheet": sheet, "row": index + 1}
                )
                all_documents.append(doc)
    
    # 5. CSV (convertir a texto)
    csv_files = list(Path(DOCS_DIR).glob("**/*.csv"))
    for csv_file in csv_files:
        df = pd.read_csv(csv_file)
        # Convertir cada fila a un documento
        for index, row in df.iterrows():
            text = " | ".join([f"{col}: {val}" for col, val in row.items()])
            doc = Document(
                page_content=text,
                metadata={"source": csv_file.name, "row": index + 1}
            )
            all_documents.append(doc)
    
    # 6. JSON
    json_files = list(Path(DOCS_DIR).glob("**/*.json"))
    for json_file in json_files:
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            # Convertir JSON a texto legible
            text = json.dumps(data, indent=2, ensure_ascii=False)
            doc = Document(
                page_content=text,
                metadata={"source": json_file.name, "format": "json"}
            )
            all_documents.append(doc)
    
    # 7. HTML con BeautifulSoup
    from bs4 import BeautifulSoup
    html_files = list(Path(DOCS_DIR).glob("**/*.html"))
    for html_file in html_files:
        with open(html_file, 'r', encoding='utf-8') as f:
            soup = BeautifulSoup(f.read(), 'html.parser')
            text = soup.get_text(separator='\n', strip=True)
            doc = Document(
                page_content=text,
                metadata={"source": html_file.name, "format": "html"}
            )
            all_documents.append(doc)
    
    print(f"##Se cargaron {len(all_documents)} documentos de múltiples formatos.")
    return all_documents

def extract_metadata(doc):
    """
    Extrae metadatos del contenido del documento
    """
    metadata = doc.metadata.copy()
    
    # Extraer categoría del contenido
    category = "General"
    for line in doc.page_content.split('\n')[:10]:  # Buscar en las primeras 10 líneas
        if "Categoría:" in line or "category:" in line.lower():
            category = line.split(':')[-1].strip().strip('*')
            break
    
    metadata["category"] = category
    
    # Limpiar source para que sea solo el nombre del archivo
    if "source" in metadata:
        metadata["source"] = os.path.basename(metadata["source"])
    
    return metadata

def chunk_documents(documents):
    """
    Divide los documentos en fragmentos (chunks)
    """
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " ", ""]
    )
    chunks = text_splitter.split_documents(documents)
    
    # Enriquecer con metadatos
    for chunk in chunks:
        chunk.metadata = extract_metadata(chunk)
    
    print(f"##Se generaron {len(chunks)} fragmentos (chunks).")
    return chunks

def main():
    # 1. Cargar documentos
    documents = load_documents()
    
    if not documents:
        print("No se encontraron documentos en la carpeta 'docs'")
        return
    
    # 2. Chunking
    chunks = chunk_documents(documents)
    
    # 3. Modelo de embeddings
    print("##Cargando modelo de embeddings...")
    model_name = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embeddings = HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )
    
    # 4. Indexación y almacenamiento
    print("##Indexando y guardando en la base de datos vectorial...")
    if os.path.exists(PERSIST_DIR):
        print("Eliminando base de datos anterior...")
        import shutil
        import stat
        def remove_readonly(func, path, _):
            os.chmod(path, stat.S_IWRITE)
            func(path)
        shutil.rmtree(PERSIST_DIR, onexc=remove_readonly)
    
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=PERSIST_DIR
    )
    
    print("¡Proceso de ingesta completado con éxito!")
    print(f"Total de documentos: {len(documents)}")
    print(f"Total de chunks: {len(chunks)}")
    print(f"Base de datos guardada en: {os.path.abspath(PERSIST_DIR)}")
    
    # Mostrar resumen por formato
    formats = {}
    for doc in documents:
        source = doc.metadata.get("source", "unknown")
        ext = os.path.splitext(source)[1].lower()
        formats[ext] = formats.get(ext, 0) + 1
    
    print("\nResumen por formato:")
    for ext, count in sorted(formats.items()):
        print(f"  {ext}: {count} documentos")

if __name__ == "__main__":
    main()