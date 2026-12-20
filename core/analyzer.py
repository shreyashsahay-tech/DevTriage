"""Analyzer module for DevTriage.

Analyzes diagnostic findings, identifies common development environment problems,
and generates practical recommendations based on evidence.
Avoids inventing problems when evidence is insufficient.
"""

from __future__ import annotations

from typing import Any

from .diagnostics import DiagnosticFinding, FindingCategory, Severity


class AnalysisResult:
    """Result of analyzing diagnostic findings, containing problems and recommendations."""

    def __init__(self):
        self.problems: list[dict[str, Any]] = []
        self.recommendations: list[dict[str, Any]] = []
        self.overall_assessment: str = "unknown"
        self.confidence: float = 1.0

    def add_problem(
        self,
        title: str,
        description: str,
        severity: Severity,
        category: FindingCategory,
        evidence: str | None = None,
    ) -> None:
        """Add a problem to the analysis result.

        Args:
            title: Short problem title.
            description: Detailed description of the problem.
            severity: Severity level.
            category: Finding category.
            evidence: Evidence supporting this problem.
        """
        self.problems.append({
            "title": title,
            "description": description,
            "severity": severity.value,
            "category": category.value,
            "evidence": evidence,
        })

    def add_recommendation(self, rec: str, priority: int = 1) -> None:
        """Add a recommendation to fix or improve something.

        Args:
            rec: The recommendation text.
            priority: Priority level (1 = highest, higher = lower priority).
        """
        self.recommendations.append({
            "text": rec,
            "priority": priority,
        })

    def set_assessment(self, assessment: str, confidence: float = 1.0) -> None:
        """Set the overall assessment.

        Args:
            assessment: Assessment text (e.g., "healthy", "issues_found").
            confidence: Confidence score 0.0 to 1.0.
        """
        self.overall_assessment = assessment
        self.confidence = max(0.0, min(1.0, confidence))

    def to_dict(self) -> dict[str, Any]:
        """Convert analysis result to dictionary for serialization."""
        return {
            "overall_assessment": self.overall_assessment,
            "confidence": self.confidence,
            "problems": self.problems,
            "recommendations": [r["text"] for r in self.recommendations],
        }


class EnvironmentAnalyzer:
    """Analyzes diagnostic findings to identify common development environment problems
    and generate practical, evidence-based recommendations.

    Key principle: Only generate findings and recommendations when there is sufficient
    evidence from the scanner results. Avoid inventing problems.
    """

    def __init__(self, findings: list[DiagnosticFinding]):
        self.findings = findings
        self.problem_findings: list[DiagnosticFinding] = []
        self.warning_findings: list[DiagnosticFinding] = []
        self.healthy_findings: list[DiagnosticFinding] = []

    def categorize_findings(self) -> None:
        """Categorize findings by severity for analysis."""
        for finding in self.findings:
            if finding.severity == Severity.CRITICAL:
                self.problem_findings.append(finding)
            elif finding.severity == Severity.WARNING:
                self.warning_findings.append(finding)
            elif finding.severity == Severity.INFO:
                pass  # Info findings are noted but not treated as problems
            elif finding.severity == Severity.HEALTHY:
                self.healthy_findings.append(finding)

    def analyze(self) -> AnalysisResult:
        """Run full analysis on all findings and generate problems/recommendations.

        Returns:
            AnalysisResult with identified problems and practical recommendations.
        """
        result = AnalysisResult()
        self.categorize_findings()

        # Analyze critical findings
        result = self._analyze_critical_findings(result)

        # Analyze warning findings
        result = self._analyze_warning_findings(result)

        # Set overall assessment
        self._set_overall_assessment(result)

        return result

    def _analyze_critical_findings(
        self, result: AnalysisResult
    ) -> AnalysisResult:
        """Analyze critical severity findings.

        Critical findings represent missing essential tools, which are blockers
        for development work.
        """
        for finding in self.problem_findings:
            if finding.category == FindingCategory.MISSING_TOOL:
                result.add_problem(
                    title=f"Missing essential tool: {finding.tool}",
                    description=(
                        f"{finding.tool} is not installed or not accessible "
                        f"in your PATH. This tool is required for development "
                        f"work."
                    ),
                    severity=finding.severity,
                    category=finding.category,
                    evidence=finding.evidence,
                )
                result.add_recommendation(
                    f"Install {finding.tool} and ensure it is in your system PATH",
                    priority=1,
                )
            elif finding.category == FindingCategory.VERSION_TOO_OLD:
                result.add_problem(
                    title=f"Outdated {finding.tool} version",
                    description=(
                        f"{finding.tool} version {finding.evidence or 'unknown'} "
                        f"is below recommended requirements. "
                        f"This may cause compatibility issues "
                        f"with modern development tools and frameworks."
                    ),
                    severity=finding.severity,
                    category=finding.category,
                    evidence=finding.evidence,
                )
                result.add_recommendation(
                    f"Upgrade {finding.tool} to the latest stable version",
                    priority=2,
                )

        return result

    def _analyze_warning_findings(
        self, result: AnalysisResult
    ) -> AnalysisResult:
        """Analyze warning severity findings.

        Warning findings represent potential issues that may cause problems
        but are not immediate blockers.
        """
        for finding in self.warning_findings:
            if finding.category == FindingCategory.VERSION_TOO_OLD:
                # Already handled in critical analysis, skip duplicate
                continue

            elif finding.category.name == "CONFIGURATION":
                result.add_problem(
                    title=f"Configuration issue with {finding.tool}",
                    description=(
                        f"{finding.tool} is detected but version could not be "
                        f"determined. This may indicate a PATH or installation issue."
                    ),
                    severity=finding.severity,
                    category=finding.category,
                    evidence=finding.evidence,
                )
                result.add_recommendation(
                    f"Verify {finding.tool} installation and PATH configuration",
                    priority=3,
                )

            elif finding.category == FindingCategory.VERSION_MISMATCH:
                result.add_problem(
                    title=f"{finding.tool} version mismatch",
                    description=(
                        f"{finding.tool} version detection returned inconsistent "
                        f"results. Please verify the installation."
                    ),
                    severity=finding.severity,
                    category=finding.category,
                    evidence=finding.evidence,
                )
                result.add_recommendation(
                    f"Reinstall or verify {finding.tool} installation",
                    priority=3,
                )

        return result

    def _set_overall_assessment(self, result: AnalysisResult) -> None:
        """Set the overall assessment based on findings.

        Args:
            result: The AnalysisResult to update.
        """
        has_critical = any(
            p["severity"] == "critical" for p in result.problems
        )
        has_warnings = any(
            p["severity"] == "warning" for p in result.problems
        )

        if has_critical:
            result.set_assessment(
                "critical_issues",
                confidence=0.9,
            )
        elif has_warnings:
            result.set_assessment(
                "warnings",
                confidence=0.7,
            )
        elif self.problem_findings:
            result.set_assessment(
                "minor_issues",
                confidence=0.5,
            )
        else:
            result.set_assessment(
                "healthy",
                confidence=0.95,
            )


def analyze_diagnostics(
    tool_results: dict[str, any],
    findings: list[DiagnosticFinding],
) -> AnalysisResult:
    """High-level function to analyze diagnostic data and produce recommendations.

    Args:
        tool_results: Dictionary of tool names to ToolInfo objects.
        findings: List of DiagnosticFinding objects from the diagnostics engine.

    Returns:
        AnalysisResult with problems identified and recommendations generated.
    """
    analyzer = EnvironmentAnalyzer(findings)
    return analyzer.analyze()