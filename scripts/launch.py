"""Run the local API and Streamlit together. Stop with Ctrl+C."""
import argparse
import os
import subprocess
import sys
import time

import httpx


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("demo", "offline", "full"), default="demo")
    args = parser.parse_args()
    os.environ["EVIDENCERAG_MODE"] = args.mode
    port = int(os.getenv("EVIDENCERAG_PORT", "8765"))
    host = "127.0.0.1"
    import socket
    with socket.socket() as probe:
        probe.bind((host, port))
    api = subprocess.Popen([sys.executable, "-m", "uvicorn", "src.api:app",
                            "--host", host, "--port", str(port)])
    try:
        with httpx.Client(trust_env=False) as client:
            while api.poll() is None:
                try:
                    client.get(f"http://{host}:{port}/health").raise_for_status()
                    break
                except httpx.ConnectError:
                    time.sleep(0.5)
            else:
                raise SystemExit("API startup failed. Check logs above.")
        return subprocess.call([sys.executable, "-m", "streamlit", "run", "app.py",
                                "--server.address", host, "--browser.serverAddress", host,
                                "--browser.gatherUsageStats", "false"])
    except KeyboardInterrupt:
        return 0
    finally:
        if api.poll() is None:
            api.terminate()
            api.wait()


if __name__ == "__main__":
    sys.exit(main())
