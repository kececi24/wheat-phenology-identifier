"""MCP tools for local agents to schedule image audits and read flags."""
import argparse
from pathlib import Path
from typing import Any

from .audit_jobs import AuditJobs
from .settings import load_settings


def build_server(jobs):
    from mcp.server.fastmcp import FastMCP

    server = FastMCP("Tarbil dataset audit")

    @server.tool()
    def start_audit(folder: str, limit: int = 1000, mode: str = "triage") -> dict[str, Any]:
        """Queue a bounded folder audit. Use triage or all-image mode."""
        return jobs.create(folder, limit, mode)

    @server.tool()
    def list_audits() -> list[dict[str, Any]]:
        """List the most recent audit jobs."""
        return jobs.jobs()

    @server.tool()
    def get_job_status(job_id: str) -> dict[str, Any]:
        """Read the count of processed, flagged and uncertain images."""
        return jobs.status(job_id)

    @server.tool()
    def list_flags(job_id: str, after: str = "", limit: int = 100) -> list[dict[str, Any]]:
        """Read flags. Use the last path as the next cursor."""
        return jobs.flags(job_id, after, limit)

    @server.tool()
    def resume_audit(job_id: str) -> dict[str, Any]:
        """Resume an audit after restoring its model endpoint or dataset mount."""
        return jobs.resume(job_id)

    return server


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()
    try:
        server = build_server(AuditJobs(load_settings(args.config)))
    except (OSError, ValueError, ImportError) as error:
        parser.exit(1, f"{error}\n")
    server.run(transport="stdio")


if __name__ == "__main__":
    main()
