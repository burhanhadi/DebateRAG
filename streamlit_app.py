"""Open the full DebateRAG workbench from a local Streamlit session."""

import atexit
from http.server import ThreadingHTTPServer
from threading import Thread

import streamlit as st

from src.demo import DemoHandler, showcase


@st.cache_resource(show_spinner=False)
def start_workbench() -> str:
    showcase()
    server = ThreadingHTTPServer(('127.0.0.1', 0), DemoHandler)
    atexit.register(server.server_close)
    Thread(target=server.serve_forever, daemon=True, name='debaterag-workbench').start()
    return f'http://127.0.0.1:{server.server_port}'


st.set_page_config(page_title='DebateRAG', layout='wide', initial_sidebar_state='collapsed')

try:
    address = start_workbench()
except (OSError, ValueError) as error:
    st.error(f'DebateRAG could not open the local workbench. {error}')
    st.info('Open DebateRAG-Showcase.html for the standalone recorded demo.')
else:
    st.html('''
        <style>
          [data-testid="stHeader"] { display: none; }
          [data-testid="stMainBlockContainer"] { padding: 0; max-width: none; }
          [data-testid="stMainBlockContainer"] iframe { height: 100dvh; display: block; }
        </style>
    ''')
    st.iframe(address, height=820, tab_index=0)
