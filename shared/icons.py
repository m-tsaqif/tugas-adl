"""Minimal monochrome Lucide-style SVG icons and geometric brand marks (anti-AI-slop)."""
from __future__ import annotations

import base64

_PATHS: dict[str, str] = {
    "book": '<path d="M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H19a1 1 0 0 1 1 1v18a1 1 0 0 1-1 1H6.5a1 1 0 0 1 0-5H20"/>',
    "users": '<path d="M16 21v-2a4 4 0 0 0-4-4H6a4 4 0 0 0-4 4v2"/><circle cx="9" cy="7" r="4"/><path d="M22 21v-2a4 4 0 0 0-3-3.87"/><path d="M16 3.13a4 4 0 0 1 0 7.75"/>',
    "star": '<polygon points="12 2 15.09 8.26 22 9.27 17 14.14 18.18 21.02 12 17.77 5.82 21.02 7 14.14 2 9.27 8.91 8.26 12 2"/>',
    "target": '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
    "layers": '<polygon points="12 2 2 7 12 12 22 7 12 2"/><polyline points="2 17 12 22 22 17"/><polyline points="2 12 12 17 22 12"/>',
    "chart": '<path d="M3 3v18h18"/><path d="m19 9-5 5-4-4-3 3"/>',
    "bars": '<line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/>',
    "sliders": '<line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="2" y1="14" x2="6" y2="14"/><line x1="10" y1="8" x2="14" y2="8"/><line x1="18" y1="16" x2="22" y2="16"/>',
    "wave": '<path d="M2 12h2l2-5 3 10 3-14 3 12 2-5 2 2h3"/>',
    "mic": '<path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="22"/>',
    "map": '<polygon points="3 6 9 3 15 6 21 3 21 18 15 21 9 18 3 21"/><line x1="9" y1="3" x2="9" y2="18"/><line x1="15" y1="6" x2="15" y2="21"/>',
    "bolt": '<polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
    "shield": '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>',
    "check": '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>',
    "alert": '<path d="m21.73 18-8-14a2 2 0 0 0-3.48 0l-8 14A2 2 0 0 0 4 21h16a2 2 0 0 0 1.73-3Z"/><line x1="12" y1="9" x2="12" y2="13"/><line x1="12" y1="17" x2="12.01" y2="17"/>',
    "compass": '<circle cx="12" cy="12" r="10"/><polygon points="16.24 7.76 14.12 14.12 7.76 16.24 9.88 9.88 16.24 7.76"/>',
    "search": '<circle cx="11" cy="11" r="8"/><line x1="21" y1="21" x2="16.65" y2="16.65"/>',
    "cpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/>',
    "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5v14a9 3 0 0 0 18 0V5"/><path d="M3 12a9 3 0 0 0 18 0"/>',
    "award": '<circle cx="12" cy="8" r="6"/><path d="M15.477 12.89 17 22l-5-3-5 3 1.523-9.11"/>',
    "package": '<path d="m7.5 4.27 9 5.15"/><path d="M21 8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16Z"/><path d="m3.3 7 8.7 5 8.7-5"/><path d="M12 22V12"/>',
}

_BRAND_MARKS: dict[str, str] = {
    "folio": (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 36 36" fill="none">'
        '<rect width="36" height="36" rx="10" fill="#2E7D5B"/>'
        '<path d="M10 11.5C10 10.67 10.67 10 11.5 10H17C19.2 10 21 11.8 21 14V25.5C21 24.4 20.1 23.5 19 23.5H11.5C10.67 23.5 10 22.83 10 22V11.5Z" stroke="#F6F3EA" stroke-width="1.9" stroke-linejoin="round"/>'
        '<path d="M26 11.5C26 10.67 25.33 10 24.5 10H22C20.34 10 19 11.34 19 13V25.5C19 24.4 19.9 23.5 21 23.5H24.5C25.33 23.5 26 22.83 26 22V11.5Z" stroke="#DFC27D" stroke-width="1.9" stroke-linejoin="round"/>'
        "</svg>"
    ),
    "strata": (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 36 36" fill="none">'
        '<rect width="36" height="36" rx="10" fill="#2E7D5B"/>'
        '<path d="M18 9L27 13.5L18 18L9 13.5L18 9Z" stroke="#F6F3EA" stroke-width="1.9" stroke-linejoin="round"/>'
        '<path d="M9 18.5L18 23L27 18.5" stroke="#DFC27D" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"/>'
        '<path d="M9 23L18 27.5L27 23" stroke="#F6F3EA" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" opacity="0.72"/>'
        "</svg>"
    ),
    "avesonic": (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 36 36" fill="none">'
        '<rect width="36" height="36" rx="10" fill="#2E7D5B"/>'
        '<line x1="10" y1="15" x2="10" y2="21" stroke="#F6F3EA" stroke-width="2.1" stroke-linecap="round"/>'
        '<line x1="14" y1="11" x2="14" y2="25" stroke="#DFC27D" stroke-width="2.1" stroke-linecap="round"/>'
        '<line x1="18" y1="8.5" x2="18" y2="27.5" stroke="#F6F3EA" stroke-width="2.1" stroke-linecap="round"/>'
        '<line x1="22" y1="12.5" x2="22" y2="23.5" stroke="#DFC27D" stroke-width="2.1" stroke-linecap="round"/>'
        '<line x1="26" y1="15.5" x2="26" y2="20.5" stroke="#F6F3EA" stroke-width="2.1" stroke-linecap="round"/>'
        "</svg>"
    ),
    "arus": (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 36 36" fill="none">'
        '<rect width="36" height="36" rx="10" fill="#2E7D5B"/>'
        '<path d="M19.8 8.5L11.5 19.5H17.6L16.2 27.5L24.5 16.5H18.4L19.8 8.5Z" stroke="#DFC27D" stroke-width="1.9" stroke-linejoin="round" fill="rgba(223,194,125,0.18)"/>'
        "</svg>"
    ),
}


def svg_icon(name: str, color: str = "#246B4F", size: int = 19) -> str:
    """Return a data-URI <img> tag wrapping a monochrome Lucide-style SVG (safe in st.html)."""
    body = _PATHS.get(name, _PATHS["chart"])
    raw = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 24 24" fill="none" stroke="{color}" stroke-width="1.9" '
        f'stroke-linecap="round" stroke-linejoin="round">{body}</svg>'
    ).encode("utf-8")
    encoded = base64.b64encode(raw).decode("ascii")
    return (
        f'<img src="data:image/svg+xml;base64,{encoded}" alt="" '
        f'width="{size}" height="{size}" style="display:block;flex-shrink:0">'
    )


def brand_mark_data_uri(brand: str) -> str:
    """Return a base64 data URI for one of the four geometric brand marks."""
    raw = _BRAND_MARKS.get(brand.lower(), _BRAND_MARKS["folio"]).encode("utf-8")
    encoded = base64.b64encode(raw).decode("ascii")
    return f"data:image/svg+xml;base64,{encoded}"


def star_rating_html(
    rating_value: float,
    max_scale: float = 10.0,
    n_stars: int = 5,
    fill_color: str = "#C99316",
    empty_color: str = "#CBD5CE",
    size: int = 13,
) -> str:
    """Render ikon bintang proporsional (penuh, setengah, kosong) dalam satu <img> SVG data-URI."""
    scaled = max(0.0, min(float(n_stars), float(rating_value) * n_stars / max(max_scale, 1e-9)))
    rounded = round(scaled * 2.0) / 2.0
    gap = 2
    total_w = n_stars * size + (n_stars - 1) * gap
    star_pts = "12 2.2 15.05 8.38 21.88 9.37 16.94 14.18 18.1 20.98 12 17.77 5.9 20.98 7.06 14.18 2.12 9.37 8.95 8.38 12 2.2"

    parts = []
    defs = []
    for idx in range(n_stars):
        x = idx * (size + gap)
        if rounded >= idx + 1.0:
            star_svg = f'<polygon points="{star_pts}" fill="{fill_color}" stroke="{fill_color}" stroke-width="1.2" stroke-linejoin="round"/>'
        elif rounded >= idx + 0.5:
            gid = f"hs{idx}"
            defs.append(
                f'<linearGradient id="{gid}" x1="0" y1="0" x2="1" y2="0">'
                f'<stop offset="50%" stop-color="{fill_color}"/>'
                f'<stop offset="50%" stop-color="{empty_color}"/>'
                f"</linearGradient>"
            )
            star_svg = f'<polygon points="{star_pts}" fill="url(#{gid})" stroke="{fill_color}" stroke-width="1.2" stroke-linejoin="round"/>'
        else:
            star_svg = f'<polygon points="{star_pts}" fill="{empty_color}" stroke="{empty_color}" stroke-width="1.2" stroke-linejoin="round"/>'
        parts.append(f'<g transform="translate({x},0) scale({size / 24.0:.4f})">{star_svg}</g>')

    defs_block = f"<defs>{''.join(defs)}</defs>" if defs else ""
    raw = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{total_w}" height="{size}" '
        f'viewBox="0 0 {total_w} {size}">{defs_block}{"".join(parts)}</svg>'
    ).encode("utf-8")
    encoded = base64.b64encode(raw).decode("ascii")
    return (
        f'<img src="data:image/svg+xml;base64,{encoded}" alt="{rounded:.1f} dari {n_stars} bintang" '
        f'width="{total_w}" height="{size}" style="display:inline-block;vertical-align:middle;flex-shrink:0">'
    )
