"""Excel/CSV 내보내기: 리포트 항목의 표를 시트별로 저장."""
from __future__ import annotations
import csv, os


def export_tables(path, items):
    """openpyxl이 있으면 xlsx, 없으면 같은 이름 폴더에 CSV. 반환: 저장 경로."""
    tabs = [(it["title"], it["table"]) for it in items if it.get("table")]
    if not tabs:
        raise ValueError("표가 있는 항목이 없습니다")
    try:
        from openpyxl import Workbook
    except ImportError:
        d = os.path.splitext(path)[0] + "_csv"; os.makedirs(d, exist_ok=True)
        for i, (t, rows) in enumerate(tabs):
            with open(os.path.join(d, f"{i + 1}.csv"), "w", newline="", encoding="utf-8-sig") as f:
                csv.writer(f).writerows(rows)
        return d
    wb = Workbook(); wb.remove(wb.active)
    for i, (t, rows) in enumerate(tabs):
        name = "".join(c for c in f"{i + 1}_{t}" if c not in '[]:*?/\\')[:30]
        ws = wb.create_sheet(name)
        for r in rows:
            ws.append(list(r))
        for col in ws.columns:
            ws.column_dimensions[col[0].column_letter].width = max(10, min(40, max(len(str(c.value or "")) for c in col) + 2))
    wb.save(path)
    return path
