"""Run Agent C's real server on an alternate port (8812) for UI testing, so port 8800 stays free."""
import sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from mirage import config
config.PORT = 8812
from mirage import server
import uvicorn
uvicorn.run(server.create_app(), host="127.0.0.1", port=8812, log_level="warning")
