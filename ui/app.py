"""Pantalla de la API Agentes BTC.

Uso, con la API corriendo (uvicorn):
    uv run --group ui streamlit run ui/app.py

La pantalla es un cliente más de la API: todo pasa por sus endpoints, con la misma API key, los mismos
límites y los mismos guardrails. No guarda nada en disco.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st  # noqa: E402
from dotenv import dotenv_values  # noqa: E402

from ui import charts, fmt, tab_market, tab_performance  # noqa: E402
from ui.api_client import ApiClient, ApiError  # noqa: E402

DEFAULT_URL = "http://127.0.0.1:8000"
LOCAL_ADDRESSES = ("127.0.0.1", "localhost", "::1")


def unsafe_server_config() -> str:
    """Por qué la pantalla no debe correr con esta configuración de Streamlit ("" si está bien).

    La pantalla completa la API key desde .env: si escuchara en toda la red, cualquiera que llegue a ella
    podría usar la API (y gastar el LLM) con esa clave. Pasa si falta .streamlit/config.toml (una carpeta
    oculta que el Finder no copia) o si streamlit se corre desde otra carpeta.
    """
    if str(st.get_option("server.address") or "") not in LOCAL_ADDRESSES:
        return "escucharía en toda la red, no solo en esta computadora"
    if st.get_option("browser.gatherUsageStats"):
        return "enviaría estadísticas de uso a Streamlit"
    return ""


def connection_defaults() -> tuple[str, str]:
    """URL y clave por defecto: variables de entorno o el .env del proyecto (UI_API_URL, UI_API_KEY).

    Sin UI_API_KEY se usa la primera clave de API_KEYS: en una instalación local, la pantalla y la API
    comparten el mismo .env.
    """
    env_file = ROOT / ".env"
    env = {k: v or "" for k, v in dotenv_values(env_file).items()} if env_file.exists() else {}

    def get(name: str) -> str:
        return (os.environ.get(name) or env.get(name) or "").strip()

    key = get("UI_API_KEY") or next((k.strip() for k in get("API_KEYS").split(",") if k.strip()), "")
    return get("UI_API_URL") or DEFAULT_URL, key


@st.cache_data(ttl=10, show_spinner=False, max_entries=10)
def load_health(base_url: str) -> dict:
    return ApiClient(base_url, "").health()


def sidebar() -> ApiClient:
    default_url, default_key = connection_defaults()
    with st.sidebar:
        st.header("Conexión")
        url = st.text_input("URL de la API", value=default_url, key="api_url")
        key = st.text_input("API key", value=default_key, type="password", key="api_key",
                            help="Una de las claves de API_KEYS. Por defecto: UI_API_KEY o la primera de API_KEYS "
                                 "del .env.")
        client = ApiClient(url.strip(), key.strip())
        try:
            load_health(client.base_url)
            st.badge("API en línea", icon=":material/check_circle:", color="green")
        except ApiError as exc:
            st.badge("Sin conexión", icon=":material/error:", color="red")
            st.caption(fmt.md(exc.message))
            st.caption("Arrancá la API en otra terminal con `uv run uvicorn app.main:app` y tocá Reintentar.")
            if st.button("Reintentar", icon=":material/refresh:"):
                st.cache_data.clear()
                st.rerun()
            return client
        try:
            service = tab_performance.load_metrics(client.base_url, client.api_key).get("service") or {}
        except ApiError as exc:
            st.caption(fmt.md(exc.message))
            service = {}
        if service:
            provider = str(service.get("llm_provider", ""))
            st.markdown(
                f"- Proveedor: {fmt.md(fmt.PROVIDERS.get(provider, provider))}\n"
                f"- Analista: {fmt.md(service.get('analyst_model', ''))}\n"
                f"- Verificador: {fmt.md(service.get('verifier_model', ''))}\n"
                f"- Datos: {'sintéticos (offline)' if service.get('data_mode') == 'offline' else 'Binance (live)'}\n"
                f"- Versión de la API: {fmt.md(service.get('version', ''))}")
        if st.button("Actualizar datos", icon=":material/refresh:", help="Vuelve a pedir velas, métricas y la "
                                                                         "evaluación sin esperar a que venza la caché."):
            st.cache_data.clear()
            st.rerun()
        st.divider()
        st.caption("Proyecto académico (PLN III, CEIA-FIUBA). No es asesoramiento financiero.")
    return client


def main() -> None:
    st.set_page_config(page_title="Agentes BTC", page_icon=":material/currency_bitcoin:", layout="wide")
    problem = unsafe_server_config()
    if problem:  # antes de leer la clave o llamar a la API
        st.error(f"La pantalla no arranca: así, Streamlit {problem}. Falta `.streamlit/config.toml` (una carpeta "
                 "oculta que el Finder no copia) o se corrió desde otra carpeta. Desde la carpeta del proyecto: "
                 "`uv run --group ui streamlit run ui/app.py`.", icon=":material/error:")
        st.stop()
    client = sidebar()
    st.title("Agentes BTC")
    st.caption("Un analista y un verificador revisan si hay condiciones para un long en BTC, con datos de mercado, "
               "noticias, sentimiento y una base de conocimiento.")
    th = charts.theme_for(st.context.theme.type)
    tz = st.context.timezone
    market_tab, performance_tab = st.tabs(["Mercado y consulta", "Desempeño"])
    with market_tab:
        tab_market.render(client, th, tz)
    with performance_tab:
        tab_performance.render(client, th, tz)


main()
