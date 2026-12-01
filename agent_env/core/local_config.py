#!/usr/bin/env python3
"""Credential / path configuration seam for cloud-backed datasets.

Spider2-lite spans three execution backends -- local SQLite, Google BigQuery,
and Snowflake.  Cloud credentials must NEVER be hard-coded or committed; they are
read here from environment variables or an OPTIONAL git-ignored JSON file, so the
dataset adapters can stay credential-free.

Resolution order (first hit wins) for each value:
  1. process environment variable
  2. a JSON file whose path is in ``AGENT_ENV_CREDENTIALS_FILE`` (git-ignored)
  3. ``None``  -> the corresponding cloud engine reports "credentials not
     configured" and refuses to run (it never guesses or calls out blindly).

Expected environment variables:

  Benchmark files (defaults are under <repository root>/benchmarks/):
    BIRD_ROOT              BIRD development set folder (dev.json, dev_databases/)
                           (default: benchmarks/bird)
    BEAVER_DEV_FILE        BEAVER ``dev_dw.json`` (default: benchmarks/beaver/dev_dw.json)
    SPIDER2_LITE_ROOT      path to the ``spider2-lite`` directory
                           (default: benchmarks/spider2-lite)
    SPIDER2_LOCALDB_DIR    dir holding the local ``*.sqlite`` files
                           (default: <spider2-lite>/resource/databases/spider2-localdb)

  BigQuery:
    GOOGLE_APPLICATION_CREDENTIALS   path to a service-account JSON key
    BIGQUERY_PROJECT / GOOGLE_CLOUD_PROJECT   billing/compute project id
    BIGQUERY_CREDENTIAL_FILE         fallback key file used when the key above is unset
                                     (default: <repo>/bigquery_credential.json)

  Snowflake:
    SNOWFLAKE_ACCOUNT, SNOWFLAKE_USER, SNOWFLAKE_PASSWORD,
    SNOWFLAKE_WAREHOUSE, SNOWFLAKE_ROLE, SNOWFLAKE_DATABASE (optional)
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]  # agent_env/
BENCHMARKS = REPO_ROOT.parent / "benchmarks"


@lru_cache(maxsize=1)
def _cred_file() -> dict:
    p = os.environ.get("AGENT_ENV_CREDENTIALS_FILE")
    if p and Path(p).exists():
        try:
            return json.loads(Path(p).read_text())
        except Exception:
            return {}
    return {}


def get(name: str, default=None):
    """Env var first, then the git-ignored credentials JSON, then ``default``."""
    if name in os.environ and os.environ[name] != "":
        return os.environ[name]
    v = _cred_file().get(name)
    return v if v not in (None, "") else default


# ---------------------------------------------------------------- Spider2 paths


def bird_root() -> Path:
    """Return the BIRD development set folder (dev.json, dev_databases/)."""
    return Path(get("BIRD_ROOT") or BENCHMARKS / "bird")


def beaver_dev_file() -> Path:
    """Return the BEAVER question file (dev_dw.json; its ``sql`` field is the reference SQL)."""
    return Path(get("BEAVER_DEV_FILE") or BENCHMARKS / "beaver" / "dev_dw.json")


def spider2_lite_root() -> Path:
    """Return the Spider2-Lite data root, from config or the default location."""
    return Path(get("SPIDER2_LITE_ROOT") or BENCHMARKS / "spider2-lite")


def spider2_localdb_dir() -> Path:
    """Return the directory of Spider2-Lite local SQLite databases."""
    return Path(get("SPIDER2_LOCALDB_DIR") or spider2_lite_root() / "resource" / "databases" / "spider2-localdb")


# ---------------------------------------------------------------- cloud creds


def bigquery_config() -> dict | None:
    """Return BigQuery config, or ``None`` if not configured.

    Fallback: the Spider2 upstream convention of a git-ignored service-account
    key at ``BIGQUERY_CREDENTIAL_FILE`` (default ``<repo>/bigquery_credential.json``;
    its ``project_id`` doubles as the billing project when BIGQUERY_PROJECT is unset)."""
    key = get("GOOGLE_APPLICATION_CREDENTIALS")
    project = get("BIGQUERY_PROJECT") or get("GOOGLE_CLOUD_PROJECT")
    if not (key and Path(str(key)).exists()):
        upstream = Path(os.environ.get("BIGQUERY_CREDENTIAL_FILE") or REPO_ROOT / "bigquery_credential.json")
        if upstream.exists():
            key = str(upstream)
            if not project:
                try:
                    project = json.loads(upstream.read_text()).get("project_id")
                except Exception:
                    pass
    if not (key and Path(str(key)).exists()) and not project:
        return None
    return {"credentials_path": key, "project": project}


def snowflake_config() -> dict | None:
    """Return Snowflake connection kwargs, or ``None`` if not configured.

    Fallback: the Spider2 upstream convention of a git-ignored
    ``<repo>/snowflake_credential.json`` holding account/user/password/... keys."""
    account = get("SNOWFLAKE_ACCOUNT")
    user = get("SNOWFLAKE_USER")
    cfg: dict = {}
    if account and user:
        cfg = {"account": account, "user": user}
        for k, env in (
            ("password", "SNOWFLAKE_PASSWORD"),
            ("warehouse", "SNOWFLAKE_WAREHOUSE"),
            ("role", "SNOWFLAKE_ROLE"),
            ("database", "SNOWFLAKE_DATABASE"),
        ):
            v = get(env)
            if v:
                cfg[k] = v
        return cfg
    upstream = REPO_ROOT / "snowflake_credential.json"
    if upstream.exists():
        try:
            d = json.loads(upstream.read_text())
        except Exception:
            return None
        if d.get("account") and d.get("user"):
            # prefer password auth; 'token' (PAT) expires often, so it is used only without a password
            for k in ("account", "user", "password", "warehouse", "role", "database"):
                if d.get(k):
                    cfg[k] = d[k]
            if "password" not in cfg and d.get("token"):
                cfg["token"] = d["token"]
                cfg["authenticator"] = "oauth"
            return cfg
    return None
