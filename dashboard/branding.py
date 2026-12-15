"""
Identité du logiciel : nom, sous-titre et fichiers du logo.
Changer de nom ou de logo se fait uniquement ici et dans dashboard/assets/.
"""

from pathlib import Path

APP_NAME = "BD-CeNN"
APP_TAGLINE = "Simulateur d'attribution de canaux radio"
APP_AUTHOR = "Nelson Ngombo"

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
LOGO_SYMBOL = ASSETS_DIR / "symbole.svg"
PAGE_ICON = str(ASSETS_DIR / "symbole.png")
