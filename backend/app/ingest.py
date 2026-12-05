"""Transforme les fichiers de contrats en morceaux prêts pour la recherche.

Stratégie : découpage par article (titres Markdown « ## »), car un article est l'unité
de sens d'un contrat d'assurance. Les articles trop longs sont redécoupés avec recouvrement.
"""
import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

MAX_CHARS = 1200
OVERLAP = 200


@dataclass(frozen=True)
class Chunk:
    """Unité indexée : texte, document d'origine et titre de section.

    `id` identifie le morceau pendant la construction de l'index. `doc` sert au
    filtre habitation/auto ; `section` et `citation()` servent à montrer sa source.
    """
    id: str
    doc: str        # nom du document source (ex. "habitation")
    section: str    # titre de l'article
    text: str

    def citation(self) -> str:
        """Construit le libellé de source affiché à l'utilisateur."""
        return f"{self.doc} — {self.section}"


def _split_long(text: str) -> list[str]:
    """Découpe un texte long en fenêtres qui se chevauchent légèrement.

    Le recouvrement évite qu'une règle coupée exactement à la frontière perde
    son contexte. Pour un texte court, aucune découpe n'est nécessaire.
    """
    if len(text) <= MAX_CHARS:
        return [text]
    parts, start = [], 0
    while start < len(text):
        parts.append(text[start:start + MAX_CHARS])
        start += MAX_CHARS - OVERLAP
    return parts


def chunk_markdown(doc: str, content: str) -> list[Chunk]:
    """Crée un ou plusieurs chunks par titre Markdown de niveau `##`."""
    title_match = re.search(r"^# (.+)$", content, re.M)
    doc_title = title_match.group(1).strip() if title_match else doc
    sections = re.split(r"^## ", content, flags=re.M)[1:]
    chunks = []
    for i, sec in enumerate(sections):
        heading, _, body = sec.partition("\n")
        for j, part in enumerate(_split_long(body.strip())):
            # Le titre du contrat est réinjecté dans le texte indexé : améliore le retrieval
            # quand la question mentionne le type de contrat (« mon assurance auto... »).
            text = f"{doc_title}\n{heading.strip()}\n{part}"
            chunks.append(Chunk(f"{doc}-{i}-{j}", doc, heading.strip(), text))
    return chunks


def chunk_pdf(doc: str, path: Path) -> list[Chunk]:
    """Extrait le texte d'un PDF puis le découpe par longueur.

    Le PDF ne fournit pas nécessairement des titres d'articles fiables ; les
    sources sont donc nommées « extrait 1 », « extrait 2 », etc.
    """
    text = "\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return [Chunk(f"{doc}-p{j}", doc, f"extrait {j + 1}", part)
            for j, part in enumerate(_split_long(text))]


def load_documents(data_dir: Path) -> list[Chunk]:
    """Charge les `.md` et `.pdf` d'un dossier et rassemble leurs chunks."""
    chunks: list[Chunk] = []
    for path in sorted(data_dir.iterdir()):
        if path.suffix == ".md":
            chunks += chunk_markdown(path.stem, path.read_text(encoding="utf-8"))
        elif path.suffix == ".pdf":
            chunks += chunk_pdf(path.stem, path)
    return chunks
