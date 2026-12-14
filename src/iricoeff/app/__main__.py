"""python -m iricoeff.app: start the viewer in the browser.

Extra arguments go to ``streamlit run``, e.g. ``--server.port 8600``.
"""
import os
import sys


def main() -> None:
    from streamlit.web import cli

    app = os.path.join(os.path.dirname(os.path.abspath(__file__)), "main.py")
    sys.argv = ["streamlit", "run", app, *sys.argv[1:]]
    sys.exit(cli.main())


if __name__ == "__main__":
    main()
