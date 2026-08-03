from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from samatnext_ui.data.design_graph_v2 import ComponentMappings
from scripts.dataset.core import (
    assign_splits,
    cluster_near_duplicates,
    deduplicate,
    prompt_leaks,
)
from scripts.dataset.extractors import load_adapter
from scripts.dataset.fetch_sources import validate_lock


@pytest.mark.parametrize(
    ("adapter_name", "module", "imports", "jsx"),
    [
        (
            "shadcn",
            "@/components/ui/example",
            "{ Button, Card, Input }",
            "<Card><Input/><Button>Save</Button></Card>",
        ),
        (
            "radix",
            "@radix-ui/react-dialog",
            "* as Dialog",
            "<Dialog.Root><Dialog.Trigger/><Dialog.Content/></Dialog.Root>",
        ),
        (
            "headless_ui",
            "@headlessui/react",
            "{ Button, Dialog, Input }",
            "<Dialog><Input/><Button>Save</Button></Dialog>",
        ),
        (
            "mui",
            "@mui/material",
            "{ Button, Card, TextField }",
            "<Card><TextField/><Button>Save</Button></Card>",
        ),
        (
            "mantine",
            "@mantine/core",
            "{ Button, Card, TextInput }",
            "<Card><TextInput/><Button>Save</Button></Card>",
        ),
        (
            "chakra",
            "@chakra-ui/react",
            "{ Button, Card, Input }",
            "<Card><Input/><Button>Save</Button></Card>",
        ),
        (
            "ant_design",
            "antd",
            "{ Button, Card, Input }",
            "<Card><Input/><Button>Save</Button></Card>",
        ),
        (
            "ant_design_pro",
            "@ant-design/pro-components",
            "{ ProCard, ProForm, ProFormText }",
            "<ProCard><ProForm><ProFormText/></ProForm></ProCard>",
        ),
    ],
)
def test_each_adapter_uses_tsx_ast(
    tmp_path: Path, adapter_name: str, module: str, imports: str, jsx: str
) -> None:
    path = tmp_path / "AccountSettings.tsx"
    path.write_text(
        f'import {imports} from "{module}"; export const Demo = () => ({jsx});',
        encoding="utf-8",
    )
    source = {
        "repository": f"official/{adapter_name}",
        "commit": "a" * 40,
        "license_sha256": "b" * 64,
    }
    mappings = ComponentMappings(Path(__file__).parents[1] / "configs")
    result = load_adapter(adapter_name).extract(path, tmp_path, source, mappings)
    assert result.rejection is None
    assert result.record is not None
    assert result.record["task"] == "prompt_to_design_graph"
    assert result.record["target"]["serialization"] == "design-graph-v2"
    assert result.record["metadata"]["quality_score"] >= 0.80


def test_source_lock_is_complete_and_mit() -> None:
    path = Path(__file__).parents[1] / "datasets/ui_library_graph_v2/sources.lock.json"
    sources = validate_lock(json.loads(path.read_text(encoding="utf-8")))
    assert len(sources) == 8
    assert all(source["license"] == "MIT" for source in sources)


def test_dedup_near_cluster_and_split_family_isolation(tmp_path: Path) -> None:
    path = tmp_path / "Demo.tsx"
    path.write_text(
        'import { Button, Card, TextField } from "@mui/material";'
        "export const Demo=()=> <Card><TextField/><Button/></Card>",
        encoding="utf-8",
    )
    source = {"repository": "mui/material-ui", "commit": "a" * 40, "license_sha256": "b" * 64}
    mappings = ComponentMappings(Path(__file__).parents[1] / "configs")
    result = load_adapter("mui").extract(path, tmp_path, source, mappings)
    assert result.record is not None
    first = result.record
    second = deepcopy(first)
    second["id"] = "second"
    unique, report = deduplicate([first, second])
    assert len(unique) == 1
    assert report["removed"]["exact_source"] == 1
    clustered, _ = cluster_near_duplicates([first, deepcopy(first)])
    clustered[1]["id"] = "variant"
    splits = assign_splits(clustered)
    occupied = [name for name, records in splits.items() if records]
    assert len(occupied) == 1


def test_prompt_leakage_detector() -> None:
    assert prompt_leaks("Return node n17", "{}", "a" * 64)
    assert prompt_leaks('Use "schema_version" now', "{}", "a" * 64)
    assert not prompt_leaks("Create a settings form with a save button.", "{}", "a" * 64)
