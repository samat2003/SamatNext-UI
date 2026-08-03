from scripts.dataset.core import AdapterSpec
from scripts.dataset.extractors.base import extract as _extract

SPEC = AdapterSpec("ant_design", "ant-design", ("antd",), "direct_upstream_demo")


def extract(*args, **kwargs):  # type: ignore[no-untyped-def]
    return _extract(*args, spec=SPEC, **kwargs)
