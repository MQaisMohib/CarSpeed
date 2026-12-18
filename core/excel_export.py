"""Excel (.xlsx) export for the permanent vehicle plate log."""

from __future__ import annotations

import io
from datetime import datetime, tzinfo
from pathlib import Path
from typing import Any, Dict, List, Tuple

from openpyxl import Workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

COLUMNS = [
    "No.",
    "Vehicle ID",
    "Vehicle Type",
    "Number Plate",
    "Plate Confidence (%)",
    "Plate Status",
    "Date",
    "Time First Seen",
    "Time Last Seen",
    "Duration (s)",
    "Time Zone",
    "Plate Image",
]

COLUMN_WIDTHS = [6, 12, 14, 18, 20, 15, 13, 16, 16, 13, 26, 20]


def map_plate_display(plate_state: str, plate_text: str) -> Tuple[str, str]:
    """Return (number_plate_cell, plate_status_cell)."""
    if plate_state == "read" and plate_text:
        return plate_text, "Read"
    if plate_state == "uncertain":
        return (plate_text or "?"), "Uncertain"
    return "Not readable", "Not readable"


def build_excel_bytes(
    records: List[Dict[str, Any]],
    tz: tzinfo,
    tz_label: str,
) -> bytes:
    """Build an .xlsx workbook in memory from permanent log records."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Vehicle Log"

    # Header row
    ws.append(COLUMNS)
    header_font = Font(bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
    for col_idx in range(1, len(COLUMNS) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 24
    ws.freeze_panes = "A2"

    for row_num, rec in enumerate(records, start=2):
        idx = row_num - 1
        first_dt = datetime.fromtimestamp(rec["first_seen"], tz=tz)
        last_dt = datetime.fromtimestamp(rec["last_seen"], tz=tz)
        duration_s = round(max(0.0, rec["last_seen"] - rec["first_seen"]), 1)

        plate_val, status_val = map_plate_display(
            rec.get("plate_state", "looking"), rec.get("plate_text", "")
        )
        conf_pct = round(float(rec.get("plate_confidence", 0.0)) * 100.0, 1)

        ws.cell(row=row_num, column=1, value=idx)
        ws.cell(row=row_num, column=2, value=int(rec["track_id"]))
        ws.cell(row=row_num, column=3, value=str(rec["type"]))
        ws.cell(row=row_num, column=4, value=plate_val)
        ws.cell(row=row_num, column=5, value=conf_pct)
        ws.cell(row=row_num, column=6, value=status_val)

        date_cell = ws.cell(row=row_num, column=7, value=first_dt.date())
        date_cell.number_format = "yyyy-mm-dd"

        t_first = ws.cell(
            row=row_num, column=8, value=first_dt.time().replace(microsecond=0)
        )
        t_first.number_format = "hh:mm:ss"

        t_last = ws.cell(
            row=row_num, column=9, value=last_dt.time().replace(microsecond=0)
        )
        t_last.number_format = "hh:mm:ss"

        ws.cell(row=row_num, column=10, value=duration_s)
        ws.cell(row=row_num, column=11, value=tz_label)

        for c in range(1, 12):
            ws.cell(row=row_num, column=c).alignment = Alignment(vertical="center")

        img_path_str = rec.get("log_plate_path")
        if img_path_str:
            img_path = Path(img_path_str)
            if img_path.exists():
                try:
                    xl_img = XLImage(str(img_path))
                    # Scale thumbnail to ~36px tall while keeping aspect ratio
                    if xl_img.height > 0:
                        scale = 36.0 / float(xl_img.height)
                        xl_img.height = 36
                        xl_img.width = max(36, int(round(xl_img.width * scale)))
                    ws.add_image(xl_img, f"L{row_num}")
                    ws.row_dimensions[row_num].height = 32
                except Exception:
                    ws.row_dimensions[row_num].height = 20
        else:
            ws.row_dimensions[row_num].height = 20

    last_row = max(1, len(records) + 1)
    last_col_letter = get_column_letter(len(COLUMNS))
    ws.auto_filter.ref = f"A1:{last_col_letter}{last_row}"

    for col_idx, width in enumerate(COLUMN_WIDTHS, start=1):
        ws.column_dimensions[get_column_letter(col_idx)].width = width

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.getvalue()
