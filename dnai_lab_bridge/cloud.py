"""Runs DNAi on the cloud GPU worker (see worker.py) instead of this computer."""

import hashlib
import logging
import time

import numpy as np
import requests

from .dnai import from_bytes, to_bytes

# Didascalie waits 300 s for a frame: answer before it stops listening.
BUDGET_S = 280
POLL_S = 3

log = logging.getLogger("dnai-bridge")


class Cloud:
    """Called like `dnai.segment`, but runs on the worker at `url`."""

    def __init__(self, url: str, api_key: str, budget: float = BUDGET_S):
        self.url = url.rstrip("/")
        self.budget = budget
        self.session = requests.Session()
        self.session.headers["Authorization"] = f"Bearer {api_key}"
        # Jobs that outlived Didascalie's wait, so clicking again collects them
        # instead of paying for a second run.
        self.pending: dict[str, str] = {}

    def __call__(self, image: np.ndarray, **settings) -> np.ndarray:
        deadline = time.monotonic() + self.budget
        params = {k: v for k, v in settings.items() if v is not None}
        key = hashlib.sha256(image.tobytes() + repr((image.shape, params)).encode()).hexdigest()

        if key not in self.pending:
            log.info("Uploading to %s", self.url)
            response = self.session.post(
                f"{self.url}/jobs", data=to_bytes(image), params=params, timeout=self.budget
            )
            check(response)
            self.pending[key] = response.json()["job_id"]
        job = self.pending[key]

        log.info("Waiting for job %s", job)
        while time.monotonic() < deadline:
            try:
                response = self.session.get(f"{self.url}/jobs/{job}", timeout=30)
            except requests.RequestException as e:
                log.warning("Poll failed, retrying: %s", e)
                time.sleep(POLL_S)
                continue
            if response.status_code == 202:  # not done yet
                time.sleep(POLL_S)
                continue
            del self.pending[key]  # done or failed: the next click starts afresh
            check(response)
            return from_bytes(response.content)

        raise TimeoutError("DNAi is still running. Click again in a moment to collect the result.")


def check(response: requests.Response) -> None:
    if response.status_code == 401:
        raise PermissionError("The GPU worker rejected the API key.")
    if response.status_code >= 400:
        raise RuntimeError(f"GPU worker error {response.status_code}: {response.text[:200]}")
