"""Cost-gated BigQuery executor for agent probes.

The executor is deliberately narrower than the general Spider 2.0 execution
backend.  Every probe is dry-run first, and a live query is issued only when
both the per-query and campaign-wide scan limits permit it.  The class keeps
the latest execution metadata so :class:`core.tools.ProbeTool` can copy
cost and latency information into the episode trace.

Importing this module never creates a BigQuery client or makes a network call.
"""

from __future__ import annotations

import time
import re
from dataclasses import dataclass, field
from typing import Any


@dataclass
class BigQueryProbeBudget:
    """Conservative scan budget shared by all probes in one campaign process."""

    per_query_bytes: int = 6_000_000_000
    campaign_bytes: int = 500_000_000_000
    admitted_estimated_bytes: int = 0
    actual_processed_bytes: int = 0
    actual_billed_bytes: int = 0
    dry_runs: int = 0
    executions: int = 0
    cache_hits: int = 0
    rejected_per_query: int = 0
    rejected_campaign: int = 0
    dry_run_errors: int = 0
    events: list[dict[str, Any]] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "per_query_bytes": self.per_query_bytes,
            "campaign_bytes": self.campaign_bytes,
            "admitted_estimated_bytes": self.admitted_estimated_bytes,
            "actual_processed_bytes": self.actual_processed_bytes,
            "actual_billed_bytes": self.actual_billed_bytes,
            "dry_runs": self.dry_runs,
            "executions": self.executions,
            "cache_hits": self.cache_hits,
            "rejected_per_query": self.rejected_per_query,
            "rejected_campaign": self.rejected_campaign,
            "dry_run_errors": self.dry_run_errors,
        }


def _client_from_config(cfg: dict):
    from google.cloud import bigquery

    kwargs: dict[str, Any] = {}
    if cfg.get("project"):
        kwargs["project"] = cfg["project"]
    if cfg.get("credentials_path"):
        from google.oauth2 import service_account

        kwargs["credentials"] = service_account.Credentials.from_service_account_file(cfg["credentials_path"])
    return bigquery.Client(**kwargs)


class CostGatedBigQueryProbeExecutor:
    """Dry-run-first BigQuery executor with bounded result transfer and logging."""

    def __init__(
        self,
        cfg: dict,
        budget: BigQueryProbeBudget,
        item: str,
        timeout_s: float = 120.0,
        client=None,
        allowed_table_prefixes: tuple[str, ...] = (),
    ):
        self.cfg = cfg
        self.budget = budget
        self.item = item
        self.timeout_s = timeout_s
        self._client = client
        self.allowed_table_prefixes = tuple(p.rstrip(".") + "." for p in allowed_table_prefixes)
        self.last_meta: dict[str, Any] = {}

    @property
    def client(self):
        if self._client is None:
            self._client = _client_from_config(self.cfg)
        return self._client

    @staticmethod
    def _job_config(**kwargs):
        from google.cloud import bigquery

        return bigquery.QueryJobConfig(**kwargs)

    def execute(self, sql: str):
        return self.execute_capped(sql, 20)

    def execute_capped(self, sql: str, max_rows: int):
        """Return at most ``max_rows + 1`` rows so rendering can mark truncation."""
        started = time.monotonic()
        meta: dict[str, Any] = {
            "backend": "bigquery",
            "item": self.item,
            "max_rows": max_rows,
        }
        self.last_meta = meta
        try:
            # Spider 2.0 prompts use fully-qualified BigQuery names in
            # backticks.  Reject a probe that names a table outside the
            # item-specific project.dataset allowlist before any dry run.
            table_tokens = re.findall(
                r"\b(?:FROM|JOIN)\s+(`[^`]+`|[A-Za-z_][\w-]*(?:\.[A-Za-z_][\w-]*){2})",
                sql,
                flags=re.IGNORECASE,
            )
            tables = [token.strip("`") for token in table_tokens if token.strip("`").count(".") >= 2]
            outside = [
                name for name in tables if not any(name.startswith(prefix) for prefix in self.allowed_table_prefixes)
            ]
            if not self.allowed_table_prefixes:
                meta.update(status="rejected", rejection_reason="missing_scope_allowlist")
                return None, "BigQuery probe rejected because no table scope allowlist is frozen"
            if outside:
                meta.update(status="rejected", rejection_reason="outside_table_scope", outside_scope_tables=outside)
                return None, "BigQuery probe references a table outside the frozen item scope"

            dry_cfg = self._job_config(dry_run=True, use_query_cache=False)
            dry_job = self.client.query(sql, job_config=dry_cfg)
            estimate = int(getattr(dry_job, "total_bytes_processed", 0) or 0)
            self.budget.dry_runs += 1
            meta["estimated_bytes_processed"] = estimate

            if estimate > self.budget.per_query_bytes:
                self.budget.rejected_per_query += 1
                meta.update(status="rejected", rejection_reason="per_query_scan_limit")
                return None, (
                    "BigQuery probe rejected by per-query scan limit "
                    f"({estimate} > {self.budget.per_query_bytes} bytes)"
                )
            if self.budget.admitted_estimated_bytes + estimate > self.budget.campaign_bytes:
                self.budget.rejected_campaign += 1
                meta.update(status="rejected", rejection_reason="campaign_scan_limit")
                return None, (
                    "BigQuery probe rejected by campaign scan limit "
                    f"({self.budget.admitted_estimated_bytes + estimate} > "
                    f"{self.budget.campaign_bytes} bytes)"
                )

            # Reserve the dry-run estimate before execution.  Episodes are
            # sequential today, and reservation also remains safe if sharding
            # later introduces concurrent workers inside a process.
            self.budget.admitted_estimated_bytes += estimate
            live_cfg = self._job_config(
                dry_run=False,
                use_query_cache=True,
                maximum_bytes_billed=self.budget.per_query_bytes,
            )
            job = self.client.query(sql, job_config=live_cfg)
            result = job.result(timeout=self.timeout_s, max_results=max_rows + 1)
            rows = [tuple(row.values()) for row in result]
            processed = int(getattr(job, "total_bytes_processed", 0) or 0)
            billed = int(getattr(job, "total_bytes_billed", 0) or 0)
            cache_hit = bool(getattr(job, "cache_hit", False))
            self.budget.executions += 1
            self.budget.actual_processed_bytes += processed
            self.budget.actual_billed_bytes += billed
            self.budget.cache_hits += int(cache_hit)
            meta.update(
                status="executed",
                actual_bytes_processed=processed,
                actual_bytes_billed=billed,
                cache_hit=cache_hit,
                job_id=getattr(job, "job_id", None),
                rows_fetched=len(rows),
                rows_truncated=len(rows) > max_rows,
            )
            return rows, None
        except Exception as exc:
            # A dry-run error incurs no scanned bytes.  If the estimate was
            # already recorded, this was a live-query/transport failure.
            if "estimated_bytes_processed" not in meta:
                self.budget.dry_run_errors += 1
                meta["failure_stage"] = "dry_run"
            else:
                meta["failure_stage"] = "execution"
            meta.update(status="error", error_type=type(exc).__name__)
            return None, str(exc)[:300]
        finally:
            meta["latency_ms"] = round((time.monotonic() - started) * 1000, 3)
            self.budget.events.append(dict(meta))
