"""
Notifications brèves et non bloquantes du tableau de bord.
"""

import streamlit as st


def _show(message: str, fallback):
    try:
        st.toast(message)
    except Exception:
        fallback(message)


def success(message: str):
    _show(message, st.success)


def error(message: str):
    _show(message, st.error)


def warning(message: str):
    _show(message, st.warning)


def info(message: str):
    _show(message, st.info)
