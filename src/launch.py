"""Start the local server and Tk client together, then close only our server."""

import os
import subprocess
import sys
import time
from pathlib import Path

import httpx


def main():
    root = Path(__file__).resolve().parents[1]
    url = "http://127.0.0.1:8000"
    env = dict(os.environ, API_URL=url, INCIDENT_DEMO="0")
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "src.api.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            "8000",
        ],
        cwd=root,
        env=env,
    )
    try:
        with httpx.Client(timeout=2) as client:
            for _ in range(120):
                if server.poll() is not None:
                    raise RuntimeError(
                        "Не удалось запустить сервер. Проверьте порт 8000."
                    )
                try:
                    state = client.get(url + "/health").raise_for_status().json()
                except httpx.RequestError:
                    time.sleep(0.25)
                    continue
                if (
                    not state.get("model_loaded")
                    or state.get("model_version") != "incident-v1"
                ):
                    raise RuntimeError(
                        "Проверьте models/incident.joblib или запустите python -m src.train_api."
                    )
                break
            else:
                raise TimeoutError("Сервер не ответил за отведённое время.")
        subprocess.run(
            [sys.executable, "-m", "src.desktop.app"], cwd=root, env=env, check=True
        )
    finally:
        if server.poll() is None:
            server.terminate()
            server.wait()


if __name__ == "__main__":
    main()
