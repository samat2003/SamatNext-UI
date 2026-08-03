from scripts.dataset.core import AdapterSpec
from scripts.dataset.extractors.base import extract as _extract

SPEC = AdapterSpec(
    "shadcn",
    "shadcn-ui",
    ("@/registry", "@/components/ui", "@/components"),
    "direct_upstream_block",
)


def extract(*args, **kwargs):  # type: ignore[no-untyped-def]
    return _extract(*args, spec=SPEC, **kwargs)
