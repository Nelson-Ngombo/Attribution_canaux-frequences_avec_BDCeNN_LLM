"""
Mise en forme des nombres affichés : virgule décimale, espace des milliers,
précision adaptée à la grandeur. Les exports gardent les valeurs complètes.
"""

NBSP = " "


def format_number(value, decimals: int = 2) -> str:
    """Nombre français, sans zéros décimaux inutiles."""
    if value is None:
        return "n. d."
    text = f"{float(value):,.{decimals}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text == "-0":
        text = "0"
    return text.replace(",", NBSP).replace(".", ",")


def format_cost(value) -> str:
    return format_number(value, 2)


def format_ms(seconds) -> str:
    """Durée en millisecondes : trois chiffres significatifs environ."""
    if seconds is None:
        return "n. d."
    ms = float(seconds) * 1e3
    decimals = 0 if ms >= 100 else 1 if ms >= 10 else 2
    return f"{format_number(ms, decimals)} ms"


def format_percent(value, signed: bool = False) -> str:
    if value is None:
        return "non défini"
    sign = "+" if signed and value > 0 else ""
    return f"{sign}{format_number(value, 1)} %"
