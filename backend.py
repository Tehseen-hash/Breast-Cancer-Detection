"""
WSGI Entry Point for Live Server Deployment

Usage:
  - PythonAnywhere : Set WSGI file to point to this file's 'application' variable
  - Render / Heroku: Set start command to → gunicorn backend:app
  - Local run      : python backend.py
"""
import sys
import os

# Insert the project directory at the FRONT of sys.path
# This ensures our modules (app, diet_recommender, etc.) are found FIRST
# before any system-wide packages with the same name
path = os.path.dirname(os.path.abspath(__file__))
if path not in sys.path:
    sys.path.insert(0, path)  # insert(0) = highest priority, not append (lowest priority)

from app import app

# Both 'app' and 'application' are exported:
#   - Gunicorn uses:             gunicorn backend:app
#   - PythonAnywhere WSGI uses:  from backend import application
application = app

if __name__ == "__main__":
    # Get port from environment variable (Render/Heroku set this automatically)
    # Falls back to port 5000 for local runs
    port = int(os.environ.get("PORT", 5000))

    # NEVER run with debug=True in production — it exposes security risks
    app.run(host="0.0.0.0", port=port, debug=False)
