import uvicorn
import sys
import os

# Ensure the root directory of the workspace is in the python path
# so that imports like "backend.app.xxx" work correctly
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

if __name__ == "__main__":
    print("Starting Aditya-L1 Solar Flare Forecasting Backend Server...")
    uvicorn.run("backend.app.main:app", host="127.0.0.1", port=8000, reload=True)
