"""
ibm_compat.py — IBM watsonx.ai Compatibility Shim
====================================================
Provides the same public interface that agent.py and scoring.py
expect from the ``ibm_watsonx_ai`` / ``ibm_watson_machine_learning``
SDKs, but implemented as **pure HTTP calls** using only the
``requests`` library.

This approach:
  • Works on Python 3.9+ with zero additional SDK dependencies
  • Avoids the numpy/pandas binary incompatibility of
    ibm-watson-machine-learning on environments with numpy 2.x
  • Avoids the Python 3.10+ requirement of ibm-watsonx-ai >= 1.1
  • Is identical in functionality: POST to the watsonx.ai
    text-generation REST endpoint, return the generated text

Public surface (drop-in replacement)
--------------------------------------
::

    from ibm_compat import Credentials, ModelInference, GenParams

    creds = Credentials(url="https://us-south.ml.cloud.ibm.com",
                        api_key="<your-key>")

    model = ModelInference(
        model_id="ibm/granite-3-3-8b-instruct",
        credentials=creds,
        project_id="<your-project-id>",
        params={
            GenParams.MAX_NEW_TOKENS:     1024,
            GenParams.TEMPERATURE:        0.7,
            GenParams.TOP_P:             0.95,
            GenParams.TOP_K:             50,
            GenParams.REPETITION_PENALTY: 1.1,
            GenParams.STOP_SEQUENCES:    ["Human:"],
        },
    )

    text = model.generate_text(prompt="Hello, how are you?")
    print(text)

IAM token caching
-----------------
IAM tokens expire after 60 minutes.  This module caches the token
and refreshes it automatically when it is within 60 s of expiry,
reducing latency on subsequent calls.

Thread safety
-------------
Requests are made synchronously.  For concurrent Flask workers
each process maintains its own token cache — no shared state.
"""

from __future__ import annotations

import time
import threading
from typing import Any, Dict, List, Optional

import requests


# ─────────────────────────────────────────────────────────────────────────────
# GenParams — constant names matching the official SDK's GenTextParamsMetaNames
# ─────────────────────────────────────────────────────────────────────────────

class GenParams:
    """
    String keys used in the ``params`` dict passed to ``ModelInference``.
    Values match the watsonx.ai REST API field names exactly.
    """
    MAX_NEW_TOKENS:     str = "max_new_tokens"
    TEMPERATURE:        str = "temperature"
    TOP_P:              str = "top_p"
    TOP_K:              str = "top_k"
    REPETITION_PENALTY: str = "repetition_penalty"
    STOP_SEQUENCES:     str = "stop_sequences"
    MIN_NEW_TOKENS:     str = "min_new_tokens"
    DECODING_METHOD:    str = "decoding_method"
    RANDOM_SEED:        str = "random_seed"
    BEAM_WIDTH:         str = "beam_width"
    TIME_LIMIT:         str = "time_limit"


# Alias used by some older SDK imports
GenTextParamsMetaNames = GenParams


# ─────────────────────────────────────────────────────────────────────────────
# Credentials — holds endpoint URL + API key
# ─────────────────────────────────────────────────────────────────────────────

class Credentials:
    """
    Holds the IBM Cloud IAM API key and the regional watsonx.ai endpoint.

    Parameters
    ----------
    url : str
        Regional REST endpoint, e.g. ``https://us-south.ml.cloud.ibm.com``
    api_key : str
        IBM Cloud IAM API key.
    """

    def __init__(self, url: str, api_key: str) -> None:
        self.url     = url.rstrip("/")
        self.api_key = api_key


# ─────────────────────────────────────────────────────────────────────────────
# IAM token manager
# ─────────────────────────────────────────────────────────────────────────────

_IAM_TOKEN_URL = "https://iam.cloud.ibm.com/identity/token"
_TOKEN_REFRESH_BUFFER = 60          # refresh if < 60 s remain
_TIMEOUT_SECS         = 30          # HTTP timeout for IAM call

# Per-API-key token cache: { api_key: (access_token, expires_at) }
_token_cache: Dict[str, tuple] = {}
_token_lock = threading.Lock()


def _get_iam_token(api_key: str) -> str:
    """
    Return a valid IAM bearer token for *api_key*, fetching a new one
    or returning the cached token if it is still fresh.

    Raises ``RuntimeError`` on authentication failure.
    """
    with _token_lock:
        cached = _token_cache.get(api_key)
        if cached:
            token, expires_at = cached
            if time.time() < expires_at - _TOKEN_REFRESH_BUFFER:
                return token

        # Fetch fresh token
        resp = requests.post(
            _IAM_TOKEN_URL,
            data={
                "grant_type": "urn:ibm:params:oauth:grant-type:apikey",
                "apikey":     api_key,
            },
            headers={"Content-Type": "application/x-www-form-urlencoded"},
            timeout=_TIMEOUT_SECS,
        )
        if resp.status_code != 200:
            raise RuntimeError(
                f"IAM token fetch failed ({resp.status_code}): {resp.text[:200]}"
            )
        data       = resp.json()
        token      = data["access_token"]
        expires_at = time.time() + int(data.get("expires_in", 3600))
        _token_cache[api_key] = (token, expires_at)
        return token


# ─────────────────────────────────────────────────────────────────────────────
# ModelInference — mirrors ibm_watsonx_ai.foundation_models.ModelInference
# ─────────────────────────────────────────────────────────────────────────────

class ModelInference:
    """
    Thin wrapper around the watsonx.ai ``/ml/v1/text/generation`` REST endpoint.

    Parameters
    ----------
    model_id : str
        Fully-qualified Granite model ID,
        e.g. ``"ibm/granite-3-3-8b-instruct"``.
    credentials : Credentials
        IBM Cloud credentials (endpoint URL + API key).
    project_id : str
        watsonx.ai project ID.
    params : dict, optional
        Inference parameters keyed by ``GenParams`` constants.
    """

    # Watsonx.ai text generation endpoint path
    _GENERATE_PATH = "/ml/v1/text/generation?version=2023-05-29"

    def __init__(
        self,
        model_id:    str,
        credentials: Credentials,
        project_id:  str,
        params:      Optional[Dict[str, Any]] = None,
    ) -> None:
        self._model_id    = model_id
        self._credentials = credentials
        self._project_id  = project_id
        self._params      = params or {}
        self._session     = requests.Session()

    # ── Public API ────────────────────────────────────────────────────────────

    def generate_text(self, prompt: str) -> str:
        """
        Call the watsonx.ai text generation endpoint and return the
        generated text string.

        Parameters
        ----------
        prompt : str
            The full prompt to send to the model.

        Returns
        -------
        str
            The model's generated text, stripped of leading/trailing whitespace.

        Raises
        ------
        RuntimeError
            On authentication failure or non-2xx HTTP response.
        requests.Timeout
            If the API call exceeds the configured timeout.
        """
        token = _get_iam_token(self._credentials.api_key)
        url   = self._credentials.url + self._GENERATE_PATH

        # Build the request body
        payload: Dict[str, Any] = {
            "model_id":   self._model_id,
            "project_id": self._project_id,
            "input":      prompt,
            "parameters": self._build_parameters(),
        }

        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type":  "application/json",
            "Accept":        "application/json",
        }

        resp = self._session.post(
            url,
            json=payload,
            headers=headers,
            timeout=120,          # generous timeout for long generations
        )

        if resp.status_code != 200:
            raise RuntimeError(
                f"watsonx.ai generation failed ({resp.status_code}): "
                f"{resp.text[:300]}"
            )

        data = resp.json()

        # watsonx.ai wraps output in results[0].generated_text
        try:
            return (data["results"][0]["generated_text"] or "").strip()
        except (KeyError, IndexError, TypeError):
            return ""

    def generate(self, prompt: str) -> Dict[str, Any]:
        """
        Like ``generate_text`` but returns the full API response dict.
        Included for compatibility with code that inspects the raw response.
        """
        token = _get_iam_token(self._credentials.api_key)
        url   = self._credentials.url + self._GENERATE_PATH

        payload: Dict[str, Any] = {
            "model_id":   self._model_id,
            "project_id": self._project_id,
            "input":      prompt,
            "parameters": self._build_parameters(),
        }
        headers = {
            "Authorization": f"Bearer {token}",
            "Content-Type":  "application/json",
            "Accept":        "application/json",
        }
        resp = self._session.post(url, json=payload, headers=headers, timeout=120)
        if resp.status_code != 200:
            raise RuntimeError(
                f"watsonx.ai generation failed ({resp.status_code}): {resp.text[:300]}"
            )
        return resp.json()

    # ── Private helpers ───────────────────────────────────────────────────────

    def _build_parameters(self) -> Dict[str, Any]:
        """
        Convert the GenParams-keyed params dict into the REST API body format.
        Only include parameters that have been explicitly set.
        """
        p = self._params
        out: Dict[str, Any] = {}

        if GenParams.MAX_NEW_TOKENS in p:
            out["max_new_tokens"] = int(p[GenParams.MAX_NEW_TOKENS])
        if GenParams.MIN_NEW_TOKENS in p:
            out["min_new_tokens"] = int(p[GenParams.MIN_NEW_TOKENS])
        if GenParams.TEMPERATURE in p:
            out["temperature"] = float(p[GenParams.TEMPERATURE])
        if GenParams.TOP_P in p:
            out["top_p"] = float(p[GenParams.TOP_P])
        if GenParams.TOP_K in p:
            out["top_k"] = int(p[GenParams.TOP_K])
        if GenParams.REPETITION_PENALTY in p:
            out["repetition_penalty"] = float(p[GenParams.REPETITION_PENALTY])
        if GenParams.STOP_SEQUENCES in p:
            stops = p[GenParams.STOP_SEQUENCES]
            if isinstance(stops, list):
                out["stop_sequences"] = stops
        if GenParams.DECODING_METHOD in p:
            out["decoding_method"] = str(p[GenParams.DECODING_METHOD])
        if GenParams.RANDOM_SEED in p:
            out["random_seed"] = int(p[GenParams.RANDOM_SEED])

        return out
