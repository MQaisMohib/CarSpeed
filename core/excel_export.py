"""Excel (.xlsx) export and live OneDrive-synced workbook writer."""

from __future__ import annotations

import io
import logging
import os
import threading
import time
from datetime import datetime, tzinfo
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from openpyxl import Workbook, load_workbook
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

logger = logging.getLogger(__name__)

# Columns for GET /api/export.xlsx (includes embedded Plate Image)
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

# Columns for the live-synced "Plates" sheet in ONEDRIVE_XLSX_PATH
LIVE_SHEET_NAME = "Plates"
LIVE_COLUMNS = [
    "No.",
    "Vehicle ID",
    "Type",
    "Plate",
    "Confidence %",
    "Status",
    "Date",
    "Time First Seen",
    "Time Last Seen",
    "Duration",
    "Time Zone",
]
LIVE_WIDTHS = [6, 12, 14, 18, 15, 15, 13, 16, 16, 12, 26]


def map_plate_display(plate_state: str, plate_text: str) -> Tuple[str, str]:
    """Return (number_plate_cell, plate_status_cell)."""
    if plate_state == "read" and plate_text:
        return plate_text, "Read"
    if plate_state == "uncertain":
        return (plate_text or "?"), "Uncertain"
    return "Not readable", "Not readable"


def _style_header(ws: Any, columns: List[str], widths: List[int]) -> None:
    ws.append(columns)
    header_font = Font(bold=True, color="FFFFFF")
    header_fill = PatternFill(start_color="0F172A", end_color="0F172A", fill_type="solid")
    for col_idx in range(1, len(columns) + 1):
        cell = ws.cell(row=1, column=col_idx)
        cell.font = header_font
        cell.fill = header_fill
        cell.alignment = Alignment(horizontal="center", vertical="center")
    ws.row_dimensions[1].height = 24
    ws.freeze_panes = "A2"
    for col_idx, width in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(col_idx)].width = width


def build_excel_bytes(
    records: List[Dict[str, Any]],
    tz: tzinfo,
    tz_label: str,
) -> bytes:
    """Build an .xlsx workbook in memory from permanent log records."""
    wb = Workbook()
    ws = wb.active
    ws.title = "Vehicle Log"
    _style_header(ws, COLUMNS, COLUMN_WIDTHS)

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

    buf = io.BytesIO()
    wb.save(buf)
    buf.seek(0)
    return buf.getvalue()


class LiveSheetSync:
    """Background thread that atomically syncs the 'Plates' sheet every 5 seconds."""

    def __init__(
        self,
        xlsx_path: Optional[Path],
        get_records_fn: Callable[[], List[Dict[str, Any]]],
        tz: tzinfo,
        tz_label: str,
        interval_seconds: float = 5.0,
    ) -> None:
        self.xlsx_path = xlsx_path
        self._get_records = get_records_fn
        self.tz = tz
        self.tz_label = tz_label
        self.interval_seconds = interval_seconds

        self._lock = threading.Lock()
        self._dirty = False
        self._state: str = "waiting"  # "OK", "waiting", "locked"
        self._last_write: Optional[str] = None
        self._last_error: Optional[str] = None
        self._rows_written: int = 0
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def mark_dirty(self) -> None:
        with self._lock:
            self._dirty = True

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(
            target=self._sync_loop, name="sheet-sync", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        # Final best-effort flush on clean shutdown
        if self._dirty:
            self.sync_once()

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "configured": self.xlsx_path is not None,
                "path": str(self.xlsx_path) if self.xlsx_path else None,
                "state": self._state,
                "last_write": self._last_write,
                "rows_written": self._rows_written,
                "error": self._last_error,
            }

    def _sync_loop(self) -> None:
        while self._running:
            time.sleep(self.interval_seconds)
            if not self._running:
                break
            with self._lock:
                should_sync = self._dirty
            if should_sync:
                self.sync_once()

    def sync_once(self) -> bool:
        """Merge current records into ONEDRIVE_XLSX_PATH 'Plates' sheet atomically."""
        if self.xlsx_path is None or not self.xlsx_path.exists():
            with self._lock:
                self._state = "waiting"
                self._last_error = (
                    "ONEDRIVE_XLSX_PATH not set"
                    if self.xlsx_path is None
                    else f"File not found: {self.xlsx_path}"
                )
            return False

        records = self._get_records()
        if not records:
            with self._lock:
                self._dirty = False
            return True

        tmp_path = self.xlsx_path.with_name(f".{self.xlsx_path.stem}.tmp.xlsx")
        try:
            wb = load_workbook(str(self.xlsx_path))
            if LIVE_SHEET_NAME in wb.sheetnames:
                ws = wb[LIVE_SHEET_NAME]
            else:
                ws = wb.create_sheet(title=LIVE_SHEET_NAME)

            if ws.max_row < 1 or ws.cell(row=1, column=1).value != LIVE_COLUMNS[0]:
                ws.delete_rows(1, ws.max_row)
                _style_header(ws, LIVE_COLUMNS, LIVE_WIDTHS)

            # Map existing Vehicle ID (col 2) -> row index to prevent duplicates
            id_to_row: Dict[int, int] = {}
            for r in range(2, ws.max_row + 1):
                val = ws.cell(row=r, column=2).value
                if val is not None:
                    try:
                        id_to_row[int(val)] = r
                    except (TypeError, ValueError):
                        pass

            next_row = max(2, ws.max_row + 1)
            for rec in records:
                tid = int(rec["track_id"])
                row_num = id_to_row.get(tid)
                if row_num is None:
                    row_num = next_row
                    next_row += 1
                    id_to_row[tid] = row_num

                first_dt = datetime.fromtimestamp(rec["first_seen"], tz=self.tz)
                last_dt = datetime.fromtimestamp(rec["last_seen"], tz=self.tz)
                duration_s = round(max(0.0, rec["last_seen"] - rec["first_seen"]), 1)
                plate_val, status_val = map_plate_display(
                    rec.get("plate_state", "looking"), rec.get("plate_text", "")
                )
                conf_pct = round(float(rec.get("plate_confidence", 0.0)) * 100.0, 1)

                ws.cell(row=row_num, column=1, value=row_num - 1)
                ws.cell(row=row_num, column=2, value=tid)
                ws.cell(row=row_num, column=3, value=str(rec["type"]))
                ws.cell(row=row_num, column=4, value=plate_val)
                ws.cell(row=row_num, column=5, value=conf_pct)
                ws.cell(row=row_num, column=6, value=status_val)

                d_cell = ws.cell(row=row_num, column=7, value=first_dt.date())
                d_cell.number_format = "yyyy-mm-dd"
                t1_cell = ws.cell(
                    row=row_num, column=8, value=first_dt.time().replace(microsecond=0)
                )
                t1_cell.number_format = "hh:mm:ss"
                t2_cell = ws.cell(
                    row=row_num, column=9, value=last_dt.time().replace(microsecond=0)
                )
                t2_cell.number_format = "hh:mm:ss"
                ws.cell(row=row_num, column=10, value=duration_s)
                ws.cell(row=row_num, column=11, value=self.tz_label)

            last_row = max(1, ws.max_row)
            ws.auto_filter.ref = f"A1:{get_column_letter(len(LIVE_COLUMNS))}{last_row}"

            wb.save(str(tmp_path))
            os.replace(str(tmp_path), str(self.xlsx_path))

            now_str = datetime.now(self.tz).strftime("%H:%M:%S")
            with self._lock:
                self._dirty = False
                self._state = "OK"
                self._last_write = now_str
                self._rows_written = len(id_to_row)
                self._last_error = None
            return True
        except PermissionError as exc:
            logger.warning("OneDrive sheet locked (%s); will retry.", exc)
            with self._lock:
                self._state = "locked"
                self._last_error = "File is locked (open in Excel)"
            return False
        except OSError as exc:
            logger.warning("OneDrive sheet write error (%s); will retry.", exc)
            with self._lock:
                self._state = "locked"
                self._last_error = str(exc)
            return False
        except Exception as exc:
            logger.error("Unexpected sheet sync error: %s", exc)
            with self._lock:
                self._state = "waiting"
                self._last_error = str(exc)
            return False
        finally:
            if tmp_path.exists():
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass
