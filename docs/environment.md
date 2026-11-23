# Local environment

Checked on 2026-11-23 (Asia/Shanghai):

| Component | Result |
|---|---|
| Python | 3.13.5 |
| Git | 2.47.1.windows.1 |
| GitHub CLI | 2.100.0 |
| Visual Studio Code | 1.144.0, x64 |
| DuckDB | 1.4.2 in project `.venv` |
| pytest | 9.0.1 in project `.venv` |

The global DuckDB CLI was not installed. The project uses the Python DuckDB
package in an isolated virtual environment, which is sufficient for every
pipeline operation. VS Code itself is installed; its command-line launcher
reported a sandbox `chdir` restriction in the generated Codex chat directory,
not a missing installation.

