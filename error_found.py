import subprocess
import webbrowser
import time

PORT = 8501
FILE = "streamlit_car_prediction_app.py"

# Streamlit server start karo
subprocess.Popen(["streamlit", "run", FILE, "--server.port", str(PORT)])

# Thoda wait karo taaki server start ho
time.sleep(3)

# Browser open karo
webbrowser.open(f"http://localhost:{PORT}")
