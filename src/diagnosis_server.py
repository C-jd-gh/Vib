import os

from flask import Flask
from flask_cors import CORS

from config import BASE_DIR
from routes import register_routes


app = Flask(__name__, template_folder=os.path.join(BASE_DIR, "templates"))
CORS(app)
register_routes(app)


if __name__ == "__main__":
    server_port = int(os.getenv("SERVER_PORT", "5000"))
    app.run(host="0.0.0.0", port=server_port, debug=True)
