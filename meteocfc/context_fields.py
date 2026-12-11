"""Ordered HRRR products and field names for the physical-context archive."""

HOUR = (300, 360)
LAST_HOUR = tuple(range(300, 361, 15))
QUARTER = (("UGRD", "80 m above ground"), ("VGRD", "80 m above ground"),
           ("SPFH", "2 m above ground"), ("REFC", "entire atmosphere"), ("VIL", "entire atmosphere"))
BOUNDARY = (("HPBL", "surface"), ("SHTFL", "surface"), ("FRICV", "surface"), ("TMP", "surface")) + tuple(
    (name, f"{level} hybrid level") for level in (1, 3) for name in ("PRES", "TMP", "SPFH", "TKE")
)
CLOUD_LAYER = tuple((name, level) for level in ("850 mb", "700 mb")
                    for name in ("UGRD", "VGRD", "SPFH", "VVEL", "CLMR", "CIMIXR", "RWMR"))
PHYSICAL_LAYOUT = {
    "wrfsubhf": {minute: QUARTER for minute in LAST_HOUR},
    "wrfnatf": {minute: BOUNDARY for minute in HOUR},
    "wrfprsf": {minute: CLOUD_LAYER for minute in HOUR},
}


def ordered_fields(layout):
    return tuple((product, int(minute), *field) for product, timestamps in layout.items()
                 for minute, fields in timestamps.items() for field in fields)


PHYSICAL_FIELDS = ordered_fields(PHYSICAL_LAYOUT)
