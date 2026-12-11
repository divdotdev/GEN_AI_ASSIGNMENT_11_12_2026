"""Generate hostel_handbook_scanned.pdf as a 3-page image-only (scanned) PDF."""

import io
from pathlib import Path
import pymupdf
from PIL import Image, ImageDraw, ImageFont


PAGES = [
    {
        "header": "GREENFIELD COLLEGE | Hostel Handbook 2026-27",
        "footer": "Greenfield College Hostel Administration",
        "page_num": "Page 1 of 3",
        "body": [
            ("heading", "Section 1: Rooms and Timings"),
            (
                "para",
                "Hostel gates close at 10:30 pm on weekdays and at 11:30 pm on Saturdays and Sundays. "
                "Students returning after closing time must sign the late-entry register at the security desk.",
            ),
            (
                "para",
                "Each room is shared by two students. Room changes are allowed only once per semester, "
                "through a request to the hostel warden. Guests may visit only in the common lounge, "
                "between 4 pm and 8 pm. Guests are not allowed inside student rooms at any time.",
            ),
        ],
    },
    {
        "header": "GREENFIELD COLLEGE | Hostel Handbook 2026-27",
        "footer": "Greenfield College Hostel Administration",
        "page_num": "Page 2 of 3",
        "body": [
            ("heading", "Section 2: Mess and Meals"),
            (
                "para",
                "Breakfast is served from 7:30 am to 9:30 am, lunch from 12:30 pm to 2:30 pm, "
                "and dinner from 7:30 pm to 9:30 pm. Students must carry their hostel ID card "
                "to enter the dining hall.",
            ),
            (
                "para",
                "Students going home or on leave for 5 or more consecutive days may apply for a "
                "mess rebate at the mess office at least 48 hours in advance. Approved rebates "
                "refund the daily meal charge for each full day of absence.",
            ),
            (
                "para",
                "Packed meals for early morning field trips or exams can be requested at the "
                "mess counter before 6:00 pm the previous evening.",
            ),
        ],
    },
    {
        "header": "GREENFIELD COLLEGE | Hostel Handbook 2026-27",
        "footer": "Greenfield College Hostel Administration",
        "page_num": "Page 3 of 3",
        "body": [
            ("heading", "Section 3: Rules and Safety"),
            (
                "para",
                "Electric kettles, heaters and induction cooktops are not allowed in rooms. "
                "They will be confiscated and a fine of Rs 1,000 will be charged.",
            ),
            (
                "para",
                "Quiet hours are observed from 11:00 pm to 6:00 am daily. Playing loud music or "
                "causing disturbance during quiet hours will result in a warning and repeated "
                "violations may lead to disciplinary action.",
            ),
            (
                "para",
                "For medical emergencies, contact the campus health center at extension 400 or "
                "the resident warden on duty. First-aid kits are available at the security desk "
                "on the ground floor.",
            ),
        ],
    },
]


def load_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf" if bold else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def wrap_text(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont, max_width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for w in words:
        candidate = f"{current} {w}".strip()
        if draw.textlength(candidate, font=font) <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = w
    if current:
        lines.append(current)
    return lines


def render_page_png(page_data: dict) -> bytes:
    # A4 at ~200 DPI for crisp OCR without huge file size
    width, height = 1654, 2339
    margin_x = 120
    max_width = width - 2 * margin_x

    img = Image.new("RGB", (width, height), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    header_font = load_font(28)
    heading_font = load_font(44, bold=True)
    body_font = load_font(36)
    footer_font = load_font(26)

    # Header
    draw.text((margin_x, 80), page_data["header"], fill=(70, 70, 70), font=header_font)
    draw.line([(margin_x, 128), (width - margin_x, 128)], fill=(180, 180, 180), width=2)

    # Body
    y = 220
    for kind, text in page_data["body"]:
        font = heading_font if kind == "heading" else body_font
        line_step = 62 if kind == "heading" else 52
        for line in wrap_text(draw, text, font, max_width):
            draw.text((margin_x, y), line, fill=(20, 20, 20), font=font)
            y += line_step
        y += 40 if kind == "heading" else 34

    # Footer and Page Number
    draw.line([(margin_x, height - 150), (width - margin_x, height - 150)], fill=(180, 180, 180), width=2)
    draw.text((margin_x, height - 120), page_data["footer"], fill=(90, 90, 90), font=footer_font)
    draw.text((width - margin_x - 160, height - 120), page_data["page_num"], fill=(90, 90, 90), font=footer_font)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def create_pdf(output_path: str = "hostel_handbook_scanned.pdf") -> None:
    doc = pymupdf.open()
    for page_data in PAGES:
        png_bytes = render_page_png(page_data)
        page = doc.new_page(width=595, height=842)
        page.insert_image(page.rect, stream=png_bytes)
    doc.save(output_path)
    doc.close()
    print(f"Created {output_path} ({len(PAGES)} scanned image pages)")


if __name__ == "__main__":
    create_pdf()
