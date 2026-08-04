from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def inspect_repository(repo_path: Path) -> dict[str, Any]:
    """Detect package manager, frameworks, licenses, and basic structure."""
    pkg_json = repo_path / "package.json"
    pkg_data: dict[str, Any] = {}
    if pkg_json.exists():
        with open(pkg_json, "r", encoding="utf-8") as f:
            pkg_data = json.load(f)

    package_manager: str | None = None
    if (repo_path / "pnpm-lock.yaml").exists():
        package_manager = "pnpm"
    elif (repo_path / "yarn.lock").exists():
        package_manager = "yarn"
    elif (repo_path / "package-lock.json").exists():
        package_manager = "npm"
    elif (repo_path / "bun.lockb").exists():
        package_manager = "bun"

    workspace_type: str | None = None
    if pkg_data.get("workspaces"):
        workspace_type = "npm-workspaces"
    if (repo_path / "pnpm-workspace.yaml").exists():
        workspace_type = "pnpm-workspaces"
    if (repo_path / "nx.json").exists():
        workspace_type = "nx"
    if (repo_path / "turbo.json").exists():
        workspace_type = "turborepo"

    dependencies = {**pkg_data.get("dependencies", {}), **pkg_data.get("devDependencies", {})}
    frameworks: list[str] = []
    component_systems: list[str] = []

    if "react" in dependencies:
        frameworks.append("react")
    if "next" in dependencies:
        frameworks.append("next.js")
    if "vite" in dependencies:
        frameworks.append("vite")

    if any(k.startswith("@radix-ui/") for k in dependencies):
        component_systems.append("radix")
    if any(k.startswith("@mui/") for k in dependencies):
        component_systems.append("mui")
    if any(k.startswith("@chakra-ui/") for k in dependencies):
        component_systems.append("chakra")
    if any(k.startswith("@mantine/") for k in dependencies):
        component_systems.append("mantine")
    if "antd" in dependencies:
        component_systems.append("antd")
    if any(k.startswith("@heroui/") for k in dependencies):
        component_systems.append("heroui")

    scripts = pkg_data.get("scripts", {})

    license_files: list[str] = []
    declared_license = pkg_data.get("license")
    for p in repo_path.rglob("LICENSE*"):
        if p.is_file():
            license_files.append(str(p.relative_to(repo_path)))

    return {
        "package_manager": package_manager,
        "workspace_type": workspace_type,
        "frameworks": frameworks,
        "component_systems": component_systems,
        "scripts": scripts,
        "engines": pkg_data.get("engines", {}),
        "license_files": license_files,
        "declared_license": declared_license,
    }
