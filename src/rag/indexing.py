"""Indexa o PDF da dengue no Chroma local.

Execute: python -m src.rag.indexing [--images]

Com --images, as páginas que têm figuras ("Figura N") são enviadas ao Gemini, que descreve
a imagem em texto; essa descrição é indexada junto com o texto do PDF.
"""

import argparse
import base64
import re

import pymupdf
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_core.messages import HumanMessage
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.common.display import section
from src.common.llm import get_model
from src.common.paths import PDF_PATH
from src.rag.vector_store import COLLECTION_NAME, get_vector_store

FIGURE_PATTERN = re.compile(r"Figura \d+")

TRANSCRIPTION_PROMPT = """Você é um especialista em criar transcrição fiel da imagem. Comente todos os detalhes. \
Descreva valores e cores quando tiver. Inclua o que a imagem quer apresentar.
Ignore o texto da página, foque na região que contém a imagem, comentando todos os detalhes como se estivesse \
explicando para uma pessoa cega. Indique também a numeração da imagem que está na legenda."""


def load_text() -> list[Document]:
    return PyPDFLoader(str(PDF_PATH)).load()


def split_into_chunks(documents: list[Document]) -> list[Document]:
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
    return splitter.split_documents(documents)


def pages_with_figures() -> list[int]:
    with pymupdf.open(PDF_PATH) as pdf:
        return [number for number, page in enumerate(pdf) if FIGURE_PATTERN.search(page.get_text())]


def transcribe_page(model, page_number: int) -> Document:
    with pymupdf.open(PDF_PATH) as pdf:
        png = pdf.load_page(page_number).get_pixmap().tobytes("png")

    message = HumanMessage(content=[
        {"type": "text", "text": TRANSCRIPTION_PROMPT},
        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{base64.b64encode(png).decode()}"}},
    ])
    response = model.invoke([message])
    return Document(
        page_content=response.text,
        metadata={"source": str(PDF_PATH), "page": page_number, "type": "image_transcription"},
    )


def transcribe_figures() -> list[Document]:
    model = get_model(temperature=0.3)
    documents = []
    for number in pages_with_figures():
        print(f"Transcrevendo a figura da página {number + 1}...")
        documents.append(transcribe_page(model, number))
    return documents


def index(include_images: bool = False) -> None:
    section("Indexação do PDF da dengue")
    documents = split_into_chunks(load_text())
    if include_images:
        documents += transcribe_figures()

    vector_store = get_vector_store()
    vector_store.reset_collection()
    vector_store.add_documents(documents)
    print(f"{len(documents)} documentos indexados na coleção '{COLLECTION_NAME}'.")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--images", action="store_true", help="transcreve as figuras do PDF com o Gemini")
    index(include_images=parser.parse_args().images)


if __name__ == "__main__":
    main()
