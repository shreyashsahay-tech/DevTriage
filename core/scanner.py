"""Scanner module for DevTriage.

Detects development tools and captures executable paths and version information.
Uses subprocess safely with timeouts. Handles missing tools gracefully.
Never executes shell commands unnecessarily.
"""

import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from typing import Optional


@dataclass
class ToolInfo:
    """Represents a detected tool with path and version information."""
    name: str
    path: Optional[str]
    version: Optional[str]
    raw_output: Optional[str]
    healthy: bool

    @property
    def status(self) -> str:
        if self.healthy:
            return "healthy"
        if self.path is None:
            return "missing"
        return "detected"



def _run_command(
    cmd: list[str], timeout: float = 10.0
) -> tuple[Optional[str], Optional[str]]:
    """Run a command safely with timeout and return stdout/stderr."""
    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout
        )
        return (
            result.stdout.rstrip() if result.stdout else None,
            result.stderr.rstrip() if result.stderr else None,
        )
    except subprocess.TimeoutExpired:
        return None, "Command timed out"
    except FileNotFoundError:
        return None, f"Executable not found: {cmd[0]}"
    except OSError as exc:
        return None, f"Could not run {cmd[0]}: {exc}"


def _extract_version(output: Optional[str]) -> Optional[str]:
    """Extract version string from command output.

    Looks for common version patterns in output text.
    Falls back to returning the raw first line if no version pattern matches.

    Args:
        output: The stdout from running the tool command.

    Returns:
        Version string if found, otherwise None.
    """
    if not output:
        return None

    lines = output.strip().split("\n")
    if not lines:
        return None

    first_line = lines[0].strip()

    # Common version patterns to try to extract
    # Pattern: "x.y.z" or "x.y"
    version_match = re.search(r"(\d+\.\d+(?:\.\d+)?)", first_line)
    if version_match:
        return version_match.group(1)

    # If first line looks like a version, return it
    if re.match(r"^\d", first_line):
        return first_line.split()[0] if first_line.split() else None

    return None


def detect_python() -> ToolInfo:
    """Detect Python interpreter and version.

    Returns:
        ToolInfo with Python detection results.
    """
    executable = sys.executable
    # Get version info from sys
    version = sys.version.split()[0]

    # Also try running python --version for consistency
    stdout, stderr = _run_command([executable, "--version"], timeout=5.0)

    if stdout:
        # Extract version from --output which format is "Python X.Y.Z"
        ver = _extract_version(stdout)
        if ver:
            version = ver

    return ToolInfo(
        name="Python",
        path=executable if executable else None,
        version=version,
        raw_output=stdout,
        healthy=bool(executable) and version not in ("0.0.0", ""),
    )


def detect_git() -> ToolInfo:
    """Detect Git and version.

    Returns:
        ToolInfo with Git detection results.
    """
    stdout, stderr = _run_command(["git", "--version"], timeout=5.0)

    if stdout:
        version = _extract_version(stdout)
        return ToolInfo(
            name="Git",
            path=stdout.split()[0] if stdout else None,
            version=version,
            raw_output=stdout,
            healthy=True,
        )

    # Fallback: use shutil.which
    import shutil
    path = shutil.which("git")

    return ToolInfo(
        name="Git",
        path=path,
        version=None,
        raw_output=None,
        healthy=path is not None,
    )


def detect_nodejs() -> ToolInfo:
    """Detect Node.js version.

    Returns:
        ToolInfo with Node.js detection results.
    """
    # Detect node
    node_stdout, node_stderr = _run_command(["node", "--version"], timeout=5.0)

    node_version = None
    node_healthy = False

    if node_stdout:
        node_version = _extract_version(node_stdout)
        node_healthy = node_version is not None

    # Detect npm
    npm_stdout, npm_stderr = _run_command(["npm", "--version"], timeout=5.0)

    npm_version = None

    if npm_stdout:
        npm_version = _extract_version(npm_stdout)

    # If npm not found via npm command, try npm.cmd on Windows
    if npm_version is None:
        npm2_stdout, npm2_stderr = _run_command(
            ["npm.cmd", "--version"], timeout=5.0
        )
        if npm2_stdout:
            npm_version = _extract_version(npm2_stdout)

    node_path = shutil.which("node")
    return ToolInfo(
        name="Node.js",
        path=node_path,
        version=node_version,
        raw_output=node_stdout,
        healthy=node_healthy,
    )


def detect_npm() -> ToolInfo:
    """Detect npm separately (for cases where Node.js detection may differ).

    Returns:
        ToolInfo with npm detection results.
    """
    npm_stdout, npm_stderr = _run_command(["npm", "--version"], timeout=5.0)

    npm_version = None

    if npm_stdout:
        npm_version = _extract_version(npm_stdout)

    # Try npm.cmd on Windows if basic npm failed
    if npm_version is None:
        npm2_stdout, npm2_stderr = _run_command(
            ["npm.cmd", "--version"], timeout=5.0
        )
        if npm2_stdout:
            npm_version = _extract_version(npm2_stdout)

    path = _find_windows_command("npm") if sys.platform == "win32" else shutil.which("npm")

    return ToolInfo(
        name="npm",
        path=path,
        version=npm_version,
        raw_output=npm_stdout,
        healthy=npm_version is not None,
    )


def _find_windows_command(name: str) -> Optional[str]:
    """Resolve a Windows executable, preferring runnable command shims."""
    paths = [shutil.which(f"{name}.cmd"), shutil.which(f"{name}.exe"),
             shutil.which(f"{name}.bat"), shutil.which(name)]
    return next((path for path in paths if path and not path.lower().endswith(".ps1")), None)


def detect_java() -> ToolInfo:
    """Detect Java JDK and version.

    Returns:
        ToolInfo with Java detection results.
    """
    # Try 'java -version' first
    stdout, stderr = _run_command(["java", "-version"], timeout=5.0)

    version = None
    path = None

    if stdout:
        version = _extract_version(stdout)
        # Try to extract path from the error/output
        if version is None:
            # java -version often outputs to stderr on some systems
            stderr_version = _extract_version(stderr)
            if stderr_version:
                version = stderr_version

    # If java not found via java command, try where
    if path is None:
        java_stdout, _ = _run_command(["where", "java"], timeout=5.0)
        if java_stdout:
            path = java_stdout.split("\n")[0].strip()

    # If still no path, try common Java installation paths on Windows
    if path is None:
        import os
        common_paths = [
            r"C:\Program Files\Java\jdk*",
            r"C:\Program Files (x86)\Java\jdk*",
        ]
        for pattern in common_paths:
            matches = [
                p
                for p in os.listdir(r"C:\Program Files\Java")
                if p.startswith("jdk")
            ] if os.path.exists(r"C:\Program Files\Java") else []
            if matches:
                path = "C:\\Program Files\\Java\\" + matches[0] + "\\bin\\java.exe"
                break

    return ToolInfo(
        name="Java",
        path=path,
        version=version,
        raw_output=stdout,
        healthy=path is not None,
    )


def detect_gcc() -> ToolInfo:
    """Detect GCC compiler and version.

    Returns:
        ToolInfo with GCC detection results.
    """
    stdout, stderr = _run_command(["gcc", "--version"], timeout=5.0)

    version = None

    if stdout:
        version = _extract_version(stdout)
        # Also try stderr for mingw/w64 versions
        if version is None and stderr:
            version = _extract_version(stderr)

    # If gcc not found via gcc command, try where
    if version is None:
        gcc_stdout, _ = _run_command(["where", "gcc"], timeout=5.0)
        if gcc_stdout:
            path = gcc_stdout.split("\n")[0].strip()
            # Try to get version from the found executable
            ver_stdout, _ = _run_command([path, "--version"], timeout=5.0)
            if ver_stdout:
                version = _extract_version(ver_stdout)

    return ToolInfo(
        name="GCC",
        path=stdout.split()[0] if stdout else None,
        version=version,
        raw_output=stdout,
        healthy=version is not None or (stdout is not None and stdout != ""),
    )


def detect_gxx() -> ToolInfo:
    """Detect G++ compiler and version.

    Returns:
        ToolInfo with G++ detection results.
    """
    stdout, stderr = _run_command(["g++", "--version"], timeout=5.0)

    version = None

    if stdout:
        version = _extract_version(stdout)
        # Also try stderr for mingw/w64 versions
        if version is None and stderr:
            version = _extract_version(stderr)

    # If g++ not found via g++ command, try where
    if version is None:
        gxx_stdout, _ = _run_command(["where", "g++"], timeout=5.0)
        if gxx_stdout:
            path = gxx_stdout.split("\n")[0].strip()
            # Try to get version from the found executable
            ver_stdout, _ = _run_command([path, "--version"], timeout=5.0)
            if ver_stdout:
                version = _extract_version(ver_stdout)

    return ToolInfo(
        name="G++",
        path=stdout.split()[0] if stdout else None,
        version=version,
        raw_output=stdout,
        healthy=version is not None or (stdout is not None and stdout != ""),
    )


def run_full_scan() -> dict[str, ToolInfo]:
    """Run complete tool detection scan.

    Returns:
        Dictionary mapping tool names to ToolInfo objects.
    """
    return {
        "Python": detect_python(),
        "Git": detect_git(),
        "Node.js": detect_nodejs(),
        "npm": detect_npm(),
        "Java": detect_java(),
        "GCC": detect_gcc(),
        "G++": detect_gxx(),
    }
