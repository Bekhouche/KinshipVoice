"""
ISO 3166-1 country code to world-region mapping used by the region analysis.

Usage:
    python src/country_regions.py
"""

REGION_UNKNOWN = "Unmapped/Unknown"

_REGIONS = {
    "North America": ["US", "CA", "MX"],
    "Central America & Caribbean": [
        "GT", "BZ", "SV", "HN", "NI", "CR", "PA",
        "CU", "JM", "HT", "DO", "BS", "TT", "BB", "AG", "GD", "LC", "VC", "DM", "KN",
    ],
    "South America": ["AR", "BO", "BR", "CL", "CO", "EC", "GY", "PY", "PE", "SR", "UY", "VE"],
    "Northern & Western Europe": [
        "DK", "EE", "FI", "IS", "IE", "LV", "LT", "NO", "SE", "GB",
        "AT", "BE", "FR", "DE", "LU", "MC", "NL", "CH",
    ],
    "Southern & Eastern Europe": [
        "AL", "AD", "BA", "HR", "GR", "IT", "MT", "ME", "MK", "PT", "SM", "RS", "SI", "ES", "VA", "XK",
        "BY", "BG", "CZ", "HU", "MD", "PL", "RO", "RU", "SK", "UA",
    ],
    "North Africa & Middle East": [
        "DZ", "EG", "LY", "MA", "SD", "TN",
        "BH", "IR", "IQ", "IL", "JO", "KW", "LB", "OM", "PS", "QA", "SA", "SY", "TR", "AE", "YE",
    ],
    "Sub-Saharan Africa": [
        "AO", "BJ", "BW", "BF", "BI", "CM", "CV", "CF", "TD", "KM", "CG", "CD", "CI", "DJ",
        "GQ", "ER", "SZ", "ET", "GA", "GM", "GH", "GN", "GW", "KE", "LS", "LR", "MG", "MW",
        "ML", "MR", "MU", "MZ", "NA", "NE", "NG", "RW", "ST", "SN", "SC", "SL", "SO", "ZA",
        "SS", "TZ", "TG", "UG", "ZM", "ZW",
    ],
    "Central Asia": ["KZ", "KG", "TJ", "TM", "UZ", "AF"],
    "South Asia": ["BD", "BT", "IN", "MV", "NP", "PK", "LK"],
    "East Asia": ["CN", "HK", "JP", "KP", "KR", "MO", "MN", "TW"],
    "Southeast Asia": ["BN", "KH", "ID", "LA", "MY", "MM", "PH", "SG", "TH", "TL", "VN"],
    "Oceania": ["AU", "FJ", "KI", "MH", "FM", "NR", "NZ", "PW", "PG", "WS", "SB", "TO", "TV", "VU"],
}

ISO_TO_REGION = {code: region for region, codes in _REGIONS.items() for code in codes}


def region_of(iso_code):
    """iso_code: a value from the canonicalized *_country_iso columns, e.g.
    "IN", "US", or "UNK:Some Weird String" (canonicalize_metadata.py's
    unresolved-value marker). Returns REGION_UNKNOWN for anything not in the
    table above, including every "UNK:" value and the empty string (missing
    country)."""
    return ISO_TO_REGION.get((iso_code or "").strip().upper(), REGION_UNKNOWN)
