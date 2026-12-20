"""Diagnostics module for DevTriage.

Validates scanner results, identifies missing tools,
detects basic PATH and version-related problems,
and generates structured diagnostic findings with severity levels.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class Severity(Enum):
    """Severity levels for diagnostic findings."""
    CRITICAL = "critical"
    WARNING = "warning"
    INFO = "info"
    HEALTHY = "healthy"


class FindingCategory(Enum):
    """Categories of diagnostic findings."""
    MISSING_TOOL = "missing_tool"
    VERSION_TOO_OLD = "version_too_old"
    VERSION_MISMATCH = "version_mismatch"
    PATH_ISSUE = "path_issue"
    CONFIGURATION = "configuration"
    HEALTHY = "healthy"


@dataclass
class DiagnosticFinding:
    """A single diagnostic finding with severity and category."""
    tool: str
    message: str
    severity: Severity
    category: FindingCategory
    suggestion: str | None = None
    evidence: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert finding to dictionary for serialization."""
        return {
            "tool": self.tool,
            "message": self.message,
            "severity": self.severity.value,
            "category": self.category.value,
            "suggestion": self.suggestion,
            "evidence": self.evidence,
        }


@dataclass
class ScanResults:
    """Container for all diagnostic findings from a scan."""
    tool_results: dict[str, any]
    findings: list[DiagnosticFinding]
    healthy: bool
    timestamp: str

    def to_dict(self) -> dict[str, Any]:
        """Convert scan results to dictionary for serialization."""
        return {
            "tool_results": {
                name: {
                    "name": info.name,
                    "path": info.path,
                    "version": info.version,
                    "healthy": info.healthy,
                    "status": info.status,
                }
                for name, info in self.tool_results.items()
            },
            "findings": [f.to_dict() for f in self.findings],
            "healthy": self.healthy,
            "timestamp": self.timestamp,
        }


class DiagnosticsEngine:
    """Engine that analyzes scanner results and generates diagnostic findings."""

    def __init__(self, tool_results: dict[str, any] | None = None):
        self.tool_results = tool_results or {}
        self.findings: list[DiagnosticFinding] = []

    def analyze_tool(self, name: str, info: any) -> list[DiagnosticFinding]:
        """Analyze a single tool's detection results and generate findings.

        Args:
            name: Name of the tool.
            info: ToolInfo object from scanner.

        Returns:
            List of diagnostic findings for this tool.
        """
        findings: list[DiagnosticFinding] = []

        if not info.healthy:
            # Tool is missing or has issues
            if info.path is None:
                findings.append(DiagnosticFinding(
                    tool=name,
                    message=f"{name} is not installed or not accessible in PATH",
                    severity=Severity.CRITICAL,
                    category=FindingCategory.MISSING_TOOL,
                    suggestion=f"Install {name} and ensure it is in your system PATH",
                    evidence="No executable path found",
                ))
            else:
                findings.append(DiagnosticFinding(
                    tool=name,
                    message=f"{name} detected at {info.path}",
                    severity=Severity.WARNING,
                    category=FindingCategory.MISSING_TOOL,
                    suggestion=f"{name} is at {info.path} but version could not be determined",
                    evidence=f"Path exists but version: {info.version}",
                ))
        elif info.version is not None:
            # Tool is healthy with version info
            findings.append(DiagnosticFinding(
                tool=name,
                message=f"{name} {info.version} is installed and functional",
                severity=Severity.HEALTHY,
                category=FindingCategory.HEALTHY,
                evidence=f"Version {info.version} detected at {info.path}",
            ))
        else:
            # Tool detected but no version info
            findings.append(DiagnosticFinding(
                tool=name,
                message=f"{name} is detected but version could not be determined",
                severity=Severity.INFO,
                category=FindingCategory.CONFIGURATION,
                suggestion="Try running the tool with --version flag manually",
                evidence="Tool executable found but version output parsing failed",
            ))

        # Add version-specific checks for tools with known version requirements
        version_checks = self._get_version_checks(name, info.version)
        findings.extend(version_checks)

        return findings

    def _get_version_checks(
        self, name: str, version: str | None
    ) -> list[DiagnosticFinding]:
        """Get version-specific checks for a tool.

        Args:
            name: Name of the tool.
            version: Version string if available.

        Returns:
            List of version-related diagnostic findings.
        """
        checks: list[DiagnosticFinding] = []

        if version is None:
            return checks

        # Parse version string into comparable components
        try:
            version_parts = [int(x) for x in version.split(".")]
        except (ValueError, AttributeError):
            # Can't parse version, skip specific version checks
            return checks

        # Tool-specific version checks
        if name == "Python":
            # Python 3.10+ is recommended for modern development
            if len(version_parts) >= 2:
                major, minor = version_parts[0], version_parts[1]
                if major == 3 and minor < 10:
                    checks.append(DiagnosticFinding(
                        tool=name,
                        message=f"Python {version} is outdated. Python 3.10+ recommended",
                        severity=Severity.WARNING,
                        category=FindingCategory.VERSION_TOO_OLD,
                        suggestion="Upgrade Python to version 3.10 or newer",
                    ))

        elif name == "Git":
            # Git 2.30+ has important improvements
            if len(version_parts) >= 2:
                major, minor = version_parts[0], version_parts[1]
                if major == 2 and minor < 30:
                    checks.append(DiagnosticFinding(
                        tool=name,
                        message=f"Git {version} may lack recent features and security fixes",
                        severity=Severity.WARNING,
                        category=FindingCategory.VERSION_TOO_OLD,
                        suggestion="Upgrade Git to version 2.30 or newer",
                    ))

        elif name == "Node.js":
            # Node.js 18+ is current LTS
            if len(version_parts) >= 2:
                major, minor = version_parts[0], version_parts[1]
                if major < 18:
                    checks.append(DiagnosticFinding(
                        tool=name,
                        message=f"Node.js {version} is past current LTS. Node.js 18+ recommended",
                        severity=Severity.WARNING,
                        category=FindingCategory.VERSION_TOO_OLD,
                        suggestion="Upgrade Node.js to version 18 or newer",
                    ))

        elif name == "Java":
            # Java 11+ is recommended for modern development
            if len(version_parts) >= 2:
                major, minor = version_parts[0], version_parts[1]
                if major < 11:
                    checks.append(DiagnosticFinding(
                        tool=name,
                        message=f"Java {version} is outdated. Java 11+ recommended",
                        severity=Severity.WARNING,
                        category=FindingCategory.VERSION_TOO_OLD,
                        suggestion="Upgrade Java to version 11 or newer",
                    ))

        return checks

    def run_full_analysis(self) -> ScanResults:
        """Run full diagnostic analysis on all tool results.

        Returns:
            ScanResults containing all findings and overall health status.
        """
        self.findings = []

        for name, info in self.tool_results.items():
            tool_findings = self.analyze_tool(name, info)
            self.findings.extend(tool_findings)

        # Determine overall health
        has_critical = any(f.severity == Severity.CRITICAL for f in self.findings)
        has_warning = any(f.severity == Severity.WARNING for f in self.findings) and not has_critical

        if has_critical:
            healthy = False
        elif has_warning:
            healthy = False  # warnings still mean not fully healthy
        else:
            healthy = True

        from datetime import datetime, timezone
        timestamp = datetime.now(timezone.utc).isoformat()

        return ScanResults(
            tool_results=self.tool_results,
            findings=self.findings,
            healthy=healthy,
            timestamp=timestamp,
        )