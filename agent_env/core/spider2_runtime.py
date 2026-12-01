"""Shared Spider2 execution safeguards and refrozen-result scoring.

This module contains the small runtime surface used by the agent runs and the
EX scorer.
"""

from __future__ import annotations

from .datasets.spider2_lite import _compare_columns, _rows_to_columns


def bq_dry_run_gb(config: dict, sql: str):
    """Return ``(estimated_gb, error)`` from a cost-free BigQuery dry run."""
    try:
        from google.cloud import bigquery

        kwargs = {}
        if config.get("project"):
            kwargs["project"] = config["project"]
        if config.get("credentials_path"):
            from google.oauth2 import service_account

            kwargs["credentials"] = service_account.Credentials.from_service_account_file(config["credentials_path"])
        client = bigquery.Client(**kwargs)
        job = client.query(
            sql,
            job_config=bigquery.QueryJobConfig(
                dry_run=True,
                use_query_cache=False,
            ),
        )
        return (job.total_bytes_processed or 0) / 1e9, None
    except Exception as exc:  # surfaced to the experiment ledger
        return None, str(exc)[:300]


def score_refrozen(pred_rows, refrozen_entry: dict, metadata: dict) -> bool:
    """Compare a prediction with a re-executed Spider2 gold result.

    The comparison follows Spider2's column-containment rule and respects its
    per-item ``condition_cols`` and ``ignore_order`` metadata.
    """
    if pred_rows is None or refrozen_entry is None:
        return False

    gold_cols = _rows_to_columns([tuple(row) for row in refrozen_entry["rows"]])
    pred_cols = _rows_to_columns(pred_rows)
    condition_cols = metadata.get("condition_cols")
    ignore_order = metadata.get("ignore_order", False)
    variants = (
        condition_cols
        if condition_cols and any(isinstance(value, list) for value in condition_cols)
        else [condition_cols]
    )

    # Metadata indices describe the shipped CSV.  A refrozen SQL result can
    # expose fewer columns, so the final ``None`` variant safely checks all
    # columns when a metadata variant no longer fits.
    for variant in [*variants, None]:
        try:
            if _compare_columns(pred_cols, gold_cols, variant, ignore_order):
                return True
        except IndexError:
            continue
    return False
