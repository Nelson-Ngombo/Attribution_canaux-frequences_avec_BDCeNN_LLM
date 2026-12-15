"""
Symbole du fournisseur affiché à côté du nom d'un modèle LLM.
Les marques Claude et Gemini appartiennent à Anthropic et à Google
(fichiers SVG du paquet @lobehub/icons, licence MIT).
"""

import base64
from functools import lru_cache

from dashboard.branding import ASSETS_DIR

_ICON_FILES = {"anthropic": "modele_claude.svg", "google": "modele_gemini.svg"}
_ICON_NAMES = {"anthropic": "Claude", "google": "Gemini"}


@lru_cache(maxsize=None)
def _data_uri(filename: str) -> str:
    content = (ASSETS_DIR / filename).read_bytes()
    return "data:image/svg+xml;base64," + base64.b64encode(content).decode("ascii")


def _provider(model_id: str):
    from llm_assistant import get_model_provider
    provider = get_model_provider(model_id)
    # Modèles Gemma : servis par Google, mais sans la marque Gemini
    return None if "gemma" in (model_id or "") else provider


def icon_uri(model_id: str) -> str:
    """Symbole du modèle en data URI, ou chaîne vide."""
    filename = _ICON_FILES.get(_provider(model_id))
    return _data_uri(filename) if filename else ""


def with_icon(model_id: str, label: str) -> str:
    """Nom du modèle précédé de son symbole, pour un libellé Markdown de Streamlit."""
    uri = icon_uri(model_id)
    return f"![{_ICON_NAMES[_provider(model_id)]}]({uri}) {label}" if uri else label


def with_icon_html(model_id: str, label: str) -> str:
    """Nom du modèle précédé de son symbole, pour un bloc HTML."""
    uri = icon_uri(model_id)
    return f'<img class="model-icon" alt="" src="{uri}">{label}' if uri else label


def active_model_label() -> str:
    """Nom du modèle actif, précédé de son symbole."""
    from llm_assistant import get_active_model, get_model_catalog
    active = get_active_model()
    label = next((m["label"] for m in get_model_catalog() if m["id"] == active), active)
    return with_icon(active, label)
