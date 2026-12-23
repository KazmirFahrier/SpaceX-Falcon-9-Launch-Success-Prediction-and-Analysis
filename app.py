"""WSGI entry point for the Falcon 9 dashboard."""

from spacex_falcon.dashboard import create_app, serve

app = create_app()
server = app.server


if __name__ == "__main__":
    serve(app)
