# 📄 Chat avec votre PDF (RAG)
**Démo en ligne :** https://cybsten-chat-pdf.streamlit.app

Application qui répond aux questions sur un PDF (cours, contrat, livre) **à partir de son
contenu**, en indiquant les **numéros de page** utilisés.

**Stack :** Python · LangChain · ChromaDB · FastEmbed · Streamlit · Groq / Ollama / OpenAI

## Fonctionnalités

- Upload d'un PDF et conversation avec questions de suivi
- Numéros de page tirés des métadonnées, pas inventés par le modèle
- Affichage du texte source pour vérifier chaque réponse
- Message explicite quand l'information n'est pas trouvée
- Alerte quand une réponse ne cite aucune source valide
- Embeddings multilingues gratuits, calculés en local
- Reformulation de la question dans la langue du document

## Architecture

```
PDF ─► texte par page (pypdf) ─► chunks ─► embeddings (FastEmbed) ─► ChromaDB
                                                                        │
Question ─► reformulation (LLM) ─► recherche des chunks ◄───────────────┘
                                         │
                                         ▼
                        texte des pages trouvées ─► LLM ─► réponse + [p. X]
```

Choix techniques :

- **Chunks par page** : un chunk n'appartient qu'à une page, donc la citation est exacte.
- **Small-to-big retrieval** : recherche sur de petits chunks (le modèle d'embeddings est
  limité à 128 tokens), puis envoi au LLM du texte de la page.
- **Citations contrôlées** : le LLM cite des identifiants `[S1]`, convertis en pages par le code.

## Installation

Prérequis : Python 3.11 à 3.13 (testé avec 3.13).

```bash
cd chat-pdf-rag
python -m venv .venv
source .venv/bin/activate        # Windows : .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env             # Windows : copy .env.example .env
streamlit run app.py
```

L'application s'ouvre sur http://localhost:8501.
Au premier upload, le modèle d'embeddings (~220 Mo) est téléchargé depuis Internet.

## Choisir le modèle

| Fournisseur | Coût | Configuration |
|---|---|---|
| Groq (par défaut) | Offre gratuite avec limites | Créer une clé sur https://console.groq.com/keys, puis `GROQ_API_KEY` dans `.env` |
| Ollama | Gratuit, en local | Installer https://ollama.com, puis `ollama pull mistral` |
| OpenAI | Payant | `OPENAI_API_KEY` dans `.env` |

Les noms de modèles changent souvent : la liste se modifie dans `llm.py`.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

Les tests tournent hors ligne avec des embeddings et un LLM factices : ils vérifient le
pipeline (pages, citations, erreurs), pas la qualité des réponses.

## Limites

- Les PDF scannés demandent un OCR au préalable.
- Les tableaux, formules et mises en page complexes peuvent être mal extraits.
- Seules quelques pages sont consultées par question : « résume tout le livre » ne
  fonctionne pas bien.
- Le respect du « uniquement le document » repose sur le prompt : toujours vérifier les
  sources pour un usage important.
- **Confidentialité :** avec Groq ou OpenAI, la question et des extraits du document sont
  envoyés à leurs serveurs. Pour un contrat confidentiel, utiliser Ollama.
- L'index est en mémoire : il est reconstruit après un redémarrage.
- Déploiement public : avec `PUBLIC_MODE` et `GROQ_API_KEY` dans les secrets du serveur,
  les visiteurs n'ont pas besoin de clé, mais partagent le quota du propriétaire.

## Pistes d'amélioration

- Recherche hybride (BM25 + vecteurs) et reranking
- Évaluation de la qualité sur un jeu de questions (ex. RAGAS)
- Plusieurs documents à la fois, avec index persistant
- OCR intégré
