"""Interface Streamlit : uploadez un PDF et posez vos questions."""

import hashlib
import os
import re

import streamlit as st
from dotenv import load_dotenv

from llm import PROVIDERS, build_llm
from rag import FastEmbedEmbeddings, PDFError, PDFIndex, load_pdf

load_dotenv()
st.set_page_config(page_title="Chat avec votre PDF", page_icon="📄")
PUBLIC = os.getenv("PUBLIC_MODE") == "1"


@st.cache_resource(show_spinner="Chargement du modèle d'embeddings (long la 1re fois)…")
def get_embeddings():
    return FastEmbedEmbeddings()


def reset_document() -> None:
    index = st.session_state.pop("index", None)
    if index:
        index.close()
    st.session_state.pop("file_hash", None)
    st.session_state.messages = []


def safe_markdown(text: str) -> str:
    text = text.replace("![", "[")
    text = re.sub(r"(?<![\\$])\$(?!\$)", r"\\$", text)
    text = re.sub(r"\\\[(.+?)\\\]", lambda m: "\n\n$$\n" + m[1].strip() + "\n$$\n\n", text, flags=re.S)
    return re.sub(r"\\\((.+?)\\\)", lambda m: "$" + " ".join(m[1].split()) + "$", text, flags=re.S)


def show_answer(message: dict) -> None:
    st.markdown(safe_markdown(message["content"]))
    if not message.get("verified", True):
        st.warning("Réponse sans source vérifiable : à contrôler dans le document.")
    for source in message.get("sources", []):
        with st.expander(f"📄 Source : {source.page.reference}"):
            st.text(source.excerpt)


st.session_state.setdefault("messages", [])

st.title("📄 Chat avec votre PDF")
st.caption("Les réponses sont basées sur votre document, avec les numéros de page.")

with st.sidebar:
    st.header("Document")
    uploaded = st.file_uploader("Fichier PDF", type="pdf")

    st.header("Modèle")
    provider_name = st.selectbox("Fournisseur", list(PROVIDERS)[:1] if PUBLIC else list(PROVIDERS))
    provider = PROVIDERS[provider_name]
    model = st.selectbox("Modèle", provider.models)
    api_key = None
    if PUBLIC:
        api_key = os.getenv("GROQ_API_KEY")
    elif provider.key_env:
        typed = st.text_input(
            f"Clé API ({provider.key_env})",
            type="password",
            key=provider.key_env,
            help="Laissez vide si la clé est déjà dans le fichier .env",
        )
        api_key = typed or os.getenv(provider.key_env)
    max_pages = st.slider(
        "Pages consultées par question",
        2,
        8,
        4,
        help="Plus de pages = plus de contexte, mais plus de tokens consommés.",
    )
    if PUBLIC:
        max_pages = min(max_pages, 3)
        st.caption("Pas de documents confidentiels : le texte est envoyé à Groq.")
    if st.button("Effacer la conversation"):
        st.session_state.messages = []

if not uploaded:
    reset_document()
    st.info("⬅️ Ajoutez un PDF (cours, contrat, livre…) pour commencer.")
    st.stop()

data = uploaded.getvalue()
file_hash = hashlib.sha256(data).hexdigest()

if st.session_state.get("file_hash") != file_hash:
    reset_document()
    try:
        with st.spinner("Lecture du PDF…"):
            pages = load_pdf(data)
        embeddings = get_embeddings()
        bar = st.progress(0.0, text="Indexation du document…")
        index = PDFIndex(
            pages,
            embeddings,
            on_progress=lambda x: bar.progress(x, text="Indexation du document…"),
        )
        bar.empty()
    except PDFError as exc:
        st.error(str(exc))
        st.stop()
    except Exception as exc:
        st.error(f"Échec de l'indexation : {exc}")
        st.stop()
    st.session_state.index = index
    st.session_state.file_hash = file_hash

index = st.session_state.index
empty = sum(not p.text for p in index.pages.values())
st.success(f"{uploaded.name} : {len(index.pages)} pages, {index.chunk_count} extraits indexés.")
if empty:
    st.warning(f"{empty} page(s) sans texte (images ou scans) : elles sont ignorées.")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message["role"] == "user":
            st.markdown(safe_markdown(message["content"]))
        else:
            show_answer(message)

question = st.chat_input("Posez votre question sur le document…")
if question:
    if provider.key_env and not api_key:
        st.error(f"Ajoutez votre clé API {provider.key_env} dans la barre latérale ou dans .env.")
        st.stop()

    if PUBLIC:
        st.session_state.total = st.session_state.get("total", 0) + 1
        if st.session_state.total > 15:
            st.warning("Limite de 15 questions atteinte pour cette session.")
            st.stop()

    with st.chat_message("user"):
        st.markdown(safe_markdown(question))

    # Paires (question, réponse) précédentes, pour les questions de suivi.
    messages = st.session_state.messages
    history = [(q["content"], a["content"]) for q, a in zip(messages[::2], messages[1::2])]

    with st.chat_message("assistant"):
        try:
            with st.spinner("Recherche dans le document…"):
                answer = index.ask(
                    question,
                    build_llm(provider_name, model, api_key),
                    history=history,
                    max_pages=max_pages,
                )
        except Exception as exc:
            st.error(
                "Limite atteinte ou service indisponible. Réessayez dans une minute."
                if PUBLIC
                else f"Erreur du modèle : {exc}"
            )
            st.stop()
        reply = {
            "role": "assistant",
            "content": answer.text,
            "sources": answer.sources,
            "verified": answer.verified,
        }
        show_answer(reply)

    st.session_state.messages += [{"role": "user", "content": question}, reply]
