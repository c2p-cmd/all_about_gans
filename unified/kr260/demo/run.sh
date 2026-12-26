#!/bin/sh
# On the board. The page has no login, so use it on a trusted network only.
cd "$(dirname "$0")" && exec venv/bin/python -m streamlit run app.py \
    --server.address 0.0.0.0 --server.port 8501 --server.headless true --browser.gatherUsageStats false --client.toolbarMode viewer
