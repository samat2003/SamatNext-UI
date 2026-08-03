from scripts.dataset.core import AdapterSpec
from scripts.dataset.extractors.base import extract as _extract

SPEC = AdapterSpec(
    "radix", "radix-ui", ("radix-ui", "@radix-ui", "../src"), "direct_upstream_story"
)


def extract(*args, **kwargs):  # type: ignore[no-untyped-def]
    return _extract(*args, spec=SPEC, **kwargs)
