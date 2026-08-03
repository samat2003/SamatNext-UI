from scripts.dataset.core import AdapterSpec
from scripts.dataset.extractors.base import extract as _extract

SPEC = AdapterSpec(
    "mantine", "mantine", ("@mantine/core", "@mantine/carousel"), "direct_upstream_demo"
)


def extract(*args, **kwargs):  # type: ignore[no-untyped-def]
    return _extract(*args, spec=SPEC, **kwargs)
