from scripts.dataset.core import AdapterSpec
from scripts.dataset.extractors.base import extract as _extract

SPEC = AdapterSpec(
    "ant_design_pro",
    "ant-design-pro",
    ("@ant-design/pro-components",),
    "direct_application_template",
)


def extract(*args, **kwargs):  # type: ignore[no-untyped-def]
    return _extract(*args, spec=SPEC, **kwargs)
