"""Entry point for a production web server such as gunicorn (used on Render)."""

from scripts.dashboard import build_app

server = build_app().server
