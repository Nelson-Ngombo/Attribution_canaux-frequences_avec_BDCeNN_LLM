"""
Rapport d'audit PDF d'une simulation interactive.

Le document est produit par le générateur de l'expérience E10
(llm_assistant.generate_pdf_report) : mêmes rubriques, mêmes libellés.
"""

import tempfile
from pathlib import Path
from typing import Optional

from llm_assistant import generate_pdf_report


def generate_llm_pdf(case_data: dict, prompt: str, response: str, verification: dict,
                     model_name: Optional[str] = None, structured: Optional[dict] = None,
                     semantic: Optional[dict] = None,
                     truncation: Optional[dict] = None) -> Optional[bytes]:
    """
    Contenu du PDF, ou None si reportlab est absent.

    La boucle de correction est propre à E10 : le rapport affiché est à la fois
    la réponse initiale et la réponse finale.
    """
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "rapport.pdf"
        generate_pdf_report(
            case_data=case_data, prompt=prompt, raw_response=response,
            verification_initial=verification, corrected_response=response,
            verification_final=verification, output_path=path, model_name=model_name,
            verification_struct_initial=structured, verification_struct_final=structured,
            semantic_final=semantic, truncation=truncation,
        )
        return path.read_bytes() if path.exists() else None
