import time
import subprocess
import requests

def test_streamlit():
    print("Starting Streamlit app...")
    process = subprocess.Popen(["streamlit", "run", "app.py", "--server.headless", "true"])
    
    # Wait for the server to start
    time.sleep(5)
    
    try:
        response = requests.get("http://localhost:8501")
        if response.status_code == 200:
            print("Streamlit app is running successfully and returned HTTP 200.")
        else:
            print(f"App returned status code: {response.status_code}")
    except Exception as e:
        print(f"Failed to connect to Streamlit app: {e}")
    finally:
        process.terminate()

if __name__ == "__main__":
    test_streamlit()
