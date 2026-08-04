from __future__ import annotations

import json
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .statistics import SKIP_DIRS

ROLE_DIRECTORY_NAMES = {
    "applications": frozenset({"app", "apps", "applications"}),
    "packages": frozenset({"package", "packages"}),
    "examples": frozenset({"demo", "demos", "example", "examples"}),
    "stories": frozenset({"stories", "story"}),
    "tests": frozenset({"__tests__", "test", "tests"}),
    "fixtures": frozenset({"__fixtures__", "fixture", "fixtures"}),
    "documentation": frozenset({"docs", "documentation"}),
}


def _iter_files(repo_path: Path) -> Iterator[tuple[Path, list[str], list[str]]]:
    for root, dirs, files in os.walk(repo_path, topdown=True, followlinks=False):
        dirs[:] = sorted(directory for directory in dirs if directory not in SKIP_DIRS)
        yield Path(root), dirs, sorted(files)


def _detect_roles(repo_path: Path) -> dict[str, list[str]]:
    roles: dict[str, list[str]] = {role: [] for role in (*ROLE_DIRECTORY_NAMES, "configuration")}

    def add(role: str, path: Path) -> None:
        relative = str(path.relative_to(repo_path))
        if relative not in roles[role]:
            roles[role].append(relative)

    for root, directories, files in _iter_files(repo_path):
        for directory in directories:
            role_name = directory.lower()
            directory_path = root / directory
            for role, names in ROLE_DIRECTORY_NAMES.items():
                if role_name in names:
                    add(role, directory_path)

        for filename in files:
            file_path = root / filename
            lower_name = filename.lower()
            if lower_name.startswith(("license", "copying")):
                add("documentation", file_path)
            if lower_name.endswith((".stories.js", ".stories.jsx", ".stories.ts", ".stories.tsx")):
                add("stories", file_path)
            if ".test." in lower_name or ".spec." in lower_name:
                add("tests", file_path)
            if lower_name.endswith((".md", ".mdx")):
                add("documentation", file_path)
            if lower_name.endswith(
                (".config.js", ".config.cjs", ".config.mjs", ".config.ts")
            ) or Path(filename).suffix.lower() in {".json", ".toml", ".yaml", ".yml"}:
                add("configuration", file_path)

    for paths in roles.values():
        paths.sort()
    return roles


def _read_package_json(repo_path: Path) -> dict[str, Any]:
    pkg_json = repo_path / "package.json"
    if not pkg_json.exists():
        return {}
    with pkg_json.open(encoding="utf-8") as handle:
        data: Any = json.load(handle)
    if not isinstance(data, dict):
        raise ValueError("package.json must contain a JSON object")
    return data


def _detect_package_licenses(repo_path: Path) -> dict[str, str]:
    licenses: dict[str, str] = {}
    for root, _, files in _iter_files(repo_path):
        if "package.json" not in files:
            continue
        package_path = root / "package.json"
        with package_path.open(encoding="utf-8") as handle:
            data: Any = json.load(handle)
        if not isinstance(data, dict):
            raise ValueError(f"{package_path} must contain a JSON object")
        license_value = data.get("license")
        if isinstance(license_value, dict):
            license_value = license_value.get("type")
        if isinstance(license_value, str) and license_value:
            licenses[str(package_path.relative_to(repo_path))] = license_value
    return licenses


def _detect_package_manager(repo_path: Path, pkg_data: dict[str, Any]) -> str | None:
    if (repo_path / "pnpm-lock.yaml").exists():
        return "pnpm"
    if (repo_path / "yarn.lock").exists():
        return "yarn"
    if (repo_path / "package-lock.json").exists():
        return "npm"
    if (repo_path / "bun.lockb").exists() or (repo_path / "bun.lock").exists():
        return "bun"

    package_manager = pkg_data.get("packageManager")
    if isinstance(package_manager, str):
        manager = package_manager.split("@", 1)[0]
        if manager in {"npm", "pnpm", "yarn", "bun"}:
            return manager
    return None


def _detect_runtime_versions(repo_path: Path, pkg_data: dict[str, Any]) -> dict[str, str]:
    versions: dict[str, str] = {}
    engines = pkg_data.get("engines")
    if isinstance(engines, dict):
        for runtime, version in engines.items():
            if isinstance(runtime, str) and isinstance(version, str):
                versions[runtime] = version

    for filename, runtime in ((".nvmrc", "node"), (".node-version", "node")):
        path = repo_path / filename
        if path.exists() and runtime not in versions:
            value = path.read_text(encoding="utf-8").strip()
            if value:
                versions[runtime] = value

    tool_versions = repo_path / ".tool-versions"
    if tool_versions.exists():
        for line in tool_versions.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 2 and parts[0] not in versions:
                versions[parts[0]] = parts[1]

    volta = pkg_data.get("volta")
    if isinstance(volta, dict):
        for runtime, version in volta.items():
            if isinstance(runtime, str) and isinstance(version, str):
                versions.setdefault(runtime, version)
    return versions


def inspect_repository(repo_path: Path) -> dict[str, Any]:
    """Detect package tooling, frameworks, licenses, runtime, and source roles."""
    pkg_data = _read_package_json(repo_path)
    dependencies: dict[str, Any] = {}
    for dependency_group in (
        "dependencies",
        "devDependencies",
        "peerDependencies",
        "optionalDependencies",
    ):
        values = pkg_data.get(dependency_group, {})
        if isinstance(values, dict):
            dependencies.update(values)

    package_manager = _detect_package_manager(repo_path, pkg_data)

    workspace_types: list[str] = []
    if pkg_data.get("workspaces"):
        workspace_types.append("npm-workspaces")
    if (repo_path / "pnpm-workspace.yaml").exists():
        workspace_types.append("pnpm-workspaces")
    if (repo_path / "nx.json").exists() or "nx" in dependencies:
        workspace_types.append("nx")
    if (repo_path / "turbo.json").exists() or "turbo" in dependencies:
        workspace_types.append("turborepo")

    frameworks: list[str] = []
    if "react" in dependencies:
        frameworks.append("react")
    if "next" in dependencies or (repo_path / "next.config.js").exists():
        frameworks.append("next.js")
    if "vite" in dependencies or (repo_path / "vite.config.ts").exists():
        frameworks.append("vite")
    if (
        any(name.startswith("@storybook/") for name in dependencies)
        or (repo_path / ".storybook").exists()
    ):
        frameworks.append("storybook")

    component_systems: list[str] = []
    dependency_prefixes = {
        "radix": ("@radix-ui/",),
        "mui": ("@mui/",),
        "base-ui": ("@base-ui-components/",),
        "chakra": ("@chakra-ui/",),
        "mantine": ("@mantine/",),
        "ark": ("@ark-ui/",),
        "zag": ("@zag-js/",),
        "react-aria": ("react-aria-components", "@react-aria/"),
        "carbon": ("@carbon/",),
        "fluent": ("@fluentui/",),
        "heroui": ("@heroui/",),
        "shadcn": ("shadcn",),
    }
    for component, prefixes in dependency_prefixes.items():
        if any(
            name == prefix or name.startswith(prefix)
            for name in dependencies
            for prefix in prefixes
        ):
            component_systems.append(component)
    if "antd" in dependencies or "@ant-design/pro-components" in dependencies:
        component_systems.append("antd")
    if "primereact" in dependencies:
        component_systems.append("primereact")

    scripts = pkg_data.get("scripts", {})
    if not isinstance(scripts, dict) or not all(
        isinstance(name, str) and isinstance(command, str) for name, command in scripts.items()
    ):
        raise ValueError("package.json scripts must be a string-to-string object")

    runtime_versions = _detect_runtime_versions(repo_path, pkg_data)
    package_licenses = _detect_package_licenses(repo_path)
    roles = _detect_roles(repo_path)
    asset_license_notes = sorted(
        str((root / directory).relative_to(repo_path))
        for root, directories, _ in _iter_files(repo_path)
        for directory in directories
        if directory.lower()
        in {"assets", "branding", "fonts", "icons", "images", "illustrations", "logos"}
    )
    license_files = sorted(
        str(path.relative_to(repo_path))
        for root, _, files in _iter_files(repo_path)
        for filename in files
        if filename.lower().startswith(("license", "copying"))
        for path in (root / filename,)
    )
    declared_license = pkg_data.get("license")
    if isinstance(declared_license, dict):
        declared_license = declared_license.get("type")
    if not isinstance(declared_license, str):
        declared_license = None

    return {
        "package_manager": package_manager,
        "workspace_type": "+".join(workspace_types) if workspace_types else None,
        "frameworks": frameworks,
        "component_systems": component_systems,
        "scripts": scripts,
        "engines": runtime_versions,
        "runtime_versions": runtime_versions,
        "license_files": license_files,
        "asset_license_notes": asset_license_notes,
        "declared_license": declared_license,
        "package_licenses": package_licenses,
        "applications": roles["applications"],
        "packages": roles["packages"],
        "role_paths": roles,
    }
