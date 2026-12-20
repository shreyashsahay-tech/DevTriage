"""Database module for DevTriage.

Implements SQLite database for storing scan history and diagnostic findings.
Provides functions to store and retrieve previous scans with timestamps.
"""

import json
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple


class DatabaseManager:
    """Manages SQLite database for DevTriage scan persistence."""

    def __init__(self, db_path: str | None = None):
        """Initialize the database manager.

        Args:
            db_path: Path to the SQLite database file.
                     Defaults to <app_data>/.devtriage/scans.db.
        """
        if db_path is None:
            # Default to user's app data directory
            app_data = os.environ.get(
                "APPDATA", os.path.expanduser("~")
            )
            db_path = os.path.join(app_data, ".devtriage", "scans.db")

        self.db_path = db_path
        self._ensure_directory()
        self._create_tables()

    def _ensure_directory(self) -> None:
        """Ensure the database directory exists."""
        db_dir = os.path.dirname(self.db_path)
        if db_dir and not os.path.exists(db_dir):
            os.makedirs(db_dir, exist_ok=True)

    def _get_connection(self) -> sqlite3.Connection:
        """Get a database connection with default settings."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        # Enable WAL mode for better concurrency
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _create_tables(self) -> None:
        """Create database tables if they don't exist."""
        with self._get_connection() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS scans (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT NOT NULL,
                    scan_name TEXT NOT NULL,
                    tools_data TEXT NOT NULL,
                    findings_data TEXT,
                    healthy INTEGER NOT NULL DEFAULT 1,
                    UNIQUE(scan_name, timestamp)
                );

                CREATE TABLE IF NOT EXISTS scan_metadata (
                    scan_id INTEGER PRIMARY KEY,
                    scan_name TEXT NOT NULL,
                    scan_description TEXT,
                    initiated_by TEXT,
                    metadata TEXT,
                    FOREIGN KEY (scan_id) REFERENCES scans (id)
                );

                CREATE INDEX IF NOT EXISTS idx_scans_timestamp
                    ON scans(timestamp DESC);

                CREATE INDEX IF NOT EXISTS idx_scans_name
                    ON scans(scan_name);
            """)
            conn.commit()

    def store_scan(
        self,
        scan_name: str,
        tool_results: dict[str, Any],
        scan_results: Any,
        description: str | None = None,
        initiated_by: str | None = "user",
    ) -> int:
        """Store a scan result in the database.

        Args:
            scan_name: Name/identifier for this scan.
            tool_results: Dictionary of tool names to ToolInfo objects.
            scan_results: ScanResults object or serializable dict.
            description: Optional description of the scan.
            initiated_by: Who/what initiated the scan.

        Returns:
            The database row ID of the inserted scan.
        """
        # Prepare data for serialization
        tools_serialized = json.dumps(
            {
                name: {
                    "name": info["name"]
                    if isinstance(info, dict)
                    else info.name,
                    "path": info["path"]
                    if isinstance(info, dict)
                    else info.path,
                    "version": info["version"]
                    if isinstance(info, dict)
                    else info.version,
                    "healthy": info["healthy"]
                    if isinstance(info, dict)
                    else info.healthy,
                    "status": info["status"]
                    if isinstance(info, dict)
                    else info.status,
                }
                for name, info in tool_results.items()
            },
            default=str,
        )

        # Serialize findings
        findings_serialized = "[]"
        if hasattr(scan_results, "findings"):
            findings_list = []
            for f in scan_results.findings:
                if hasattr(f, "to_dict"):
                    findings_list.append(f.to_dict())
                elif isinstance(f, dict):
                    findings_list.append(f)
                else:
                    findings_list.append(
                        {
                            "tool": getattr(f, "tool", None),
                            "message": getattr(f, "message", None),
                            "severity": getattr(f, "severity", None),
                            "category": getattr(f, "category", None),
                        }
                    )
            findings_serialized = json.dumps(findings_list, default=str)
        elif isinstance(scan_results, dict) and "findings" in scan_results:
            findings_serialized = json.dumps(
                scan_results["findings"], default=str
            )

        timestamp = datetime.now(timezone.utc).isoformat()

        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                INSERT INTO scans
                (timestamp, scan_name, tools_data, findings_data, healthy)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    timestamp,
                    scan_name,
                    tools_serialized,
                    findings_serialized,
                    scan_results.healthy
                    if hasattr(scan_results, "healthy")
                    else int(scan_healthy),
                ),
            )
            scan_id = cursor.lastrowid

            # Store metadata
            conn.execute(
                """
                INSERT INTO scan_metadata
                (scan_id, scan_name, scan_description, initiated_by, metadata)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    scan_id,
                    scan_name,
                    description,
                    initiated_by,
                    json.dumps(
                        {"timestamp": timestamp, "tool_count": len(tool_results)},
                        default=str,
                    ),
                ),
            )
            conn.commit()

            return scan_id

    def retrieve_scan(self, scan_id: int) -> Optional[dict[str, Any]]:
        """Retrieve a scan by its ID.

        Args:
            scan_id: The database row ID of the scan.

        Returns:
            Dictionary with scan data, or None if not found.
        """
        with self._get_connection() as conn:
            cursor = conn.execute(
                """
                SELECT s.id, s.timestamp, s.scan_name, s.tools_data,
                       s.findings_data, s.healthy,
                       sm.scan_description, sm.initiated_by, sm.metadata
                FROM scans s
                LEFT JOIN scan_metadata sm ON s.id = sm.scan_id
                WHERE s.id = ?
                """,
                (scan_id,),
            )
            row = cursor.fetchone()

            if row is None:
                return None

            # Deserialize tools data
            tools_data = json.loads(row["tools_data"]) if row["tools_data"] else {}

            # Deserialize findings data
            findings_data = []
            if row["findings_data"] and row["findings_data"] != "[]":
                try:
                    findings_data = json.loads(row["findings_data"])
                except (json.JSONDecodeError, TypeError):
                    findings_data = []

            return {
                "id": row["id"],
                "timestamp": row["timestamp"],
                "scan_name": row["scan_name"],
                "tools": tools_data,
                "findings": findings_data,
                "healthy": row["healthy"],
                "description": row["scan_description"],
                "initiated_by": row["initiated_by"],
                "metadata": json.loads(row["metadata"]) if row["metadata"] else {},
            }

    def list_scans(
        self, limit: int = 50, older_than: float | None = None
    ) -> List[dict[str, Any]]:
        """List stored scans, most recent first.

        Args:
            limit: Maximum number of scans to return.
            older_than: Only return scans older than this timestamp
                       (ISO format string or epoch seconds).

        Returns:
            List of scan dictionaries, most recent first.
        """
        with self._get_connection() as conn:
            query = """
                SELECT s.id, s.timestamp, s.scan_name, s.tools_data,
                       s.findings_data, s.healthy
                FROM scans s
                ORDER BY s.timestamp DESC
            """
            params: list = []

            if older_than is not None:
                if isinstance(older_than, (int, float)):
                    older_than = datetime.fromtimestamp(
                        older_than, tz=timezone.utc
                    ).isoformat()
                query += " WHERE s.timestamp < ?"
                params.append(older_than)

            query += " LIMIT ?"
            params.append(limit)

            cursor = conn.execute(query, params)
            rows = cursor.fetchall()

            scans = []
            for row in rows:
                tools_data = json.loads(row["tools_data"]) if row["tools_data"] else {}

                findings_data = []
                if row["findings_data"] and row["findings_data"] != "[]":
                    try:
                        findings_data = json.loads(row["findings_data"])
                    except (json.JSONDecodeError, TypeError):
                        findings_data = []

                scans.append(
                    {
                        "id": row["id"],
                        "timestamp": row["timestamp"],
                        "scan_name": row["scan_name"],
                        "tools": tools_data,
                        "findings": findings_data,
                        "healthy": row["healthy"],
                    }
                )

            return scans

    def delete_scan(self, scan_id: int) -> bool:
        """Delete a scan by its ID.

        Args:
            scan_id: The database row ID of the scan to delete.

        Returns:
            True if scan was deleted, False if not found.
        """
        with self._get_connection() as conn:
            # Delete metadata first, then the scan
            cursor = conn.execute(
                "DELETE FROM scan_metadata WHERE scan_id = ?",
                (scan_id,),
            )
            scan_delete = conn.execute(
                "DELETE FROM scans WHERE id = ?",
                (scan_id,),
            )
            conn.commit()

            return cursor.rowcount > 0 or scan_delete.rowcount > 0

    def get_recent_scans(self, count: int = 10) -> List[dict[str, Any]]:
        """Get the most recent scans.

        Args:
            count: Number of recent scans to retrieve.

        Returns:
            List of scan dictionaries, most recent first.
        """
        return self.list_scans(limit=count)


# Convenience function for quick scan storage
def quick_store_scan(
    scan_name: str,
    tool_results: dict[str, Any],
    scan_healthy: bool,
    db_path: str | None = None,
    description: str | None = None,
) -> int:
    """Quickly store a scan results without full ScanResults object.

    Args:
        scan_name: Name/identifier for this scan.
        tool_results: Dictionary of tool names to ToolInfo objects.
        scan_healthy: Whether the scan was healthy overall.
        db_path: Optional custom database path.
        description: Optional description.

    Returns:
        The database row ID of the inserted scan.
    """
    from core.diagnostics import ScanResults

    db = DatabaseManager(db_path)

    # Create minimal ScanResults
    scan_results = ScanResults(
        tool_results=tool_results,
        findings=[],
        healthy=scan_healthy,
        timestamp=datetime.now(timezone.utc).isoformat(),
    )

    return db.store_scan(
        scan_name=scan_name,
        tool_results=tool_results,
        scan_results=scan_results,
        description=description,
    )