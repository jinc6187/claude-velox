"""[4] 원클릭 PPT 리포트 (컴팩트: 슬라이드당 그림 1~2개 + 핵심 수치)."""
from __future__ import annotations
import os
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor

NAVY = RGBColor(0x1F, 0x2A, 0x44)


def _title(slide, text):
    tb = slide.shapes.add_textbox(Inches(0.4), Inches(0.2), Inches(12.5), Inches(0.6))
    p = tb.text_frame.paragraphs[0]
    p.text = text
    p.font.size = Pt(22); p.font.bold = True; p.font.color.rgb = NAVY


def _bullets(slide, lines, x=0.4, y=0.95, w=12.5, h=1.2, size=12):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    for i, t in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = t; p.font.size = Pt(size)


def _img(slide, path, x, y, w=None, h=None):
    if path and os.path.isfile(path):
        kw = {}
        if w: kw["width"] = Inches(w)
        if h: kw["height"] = Inches(h)
        slide.shapes.add_picture(path, Inches(x), Inches(y), **kw)


def _table(slide, rows, x, y, w, col_w=None, size=9, max_rows=14):
    rows = rows[:max_rows]
    t = slide.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w),
                               Inches(0.26 * len(rows))).table
    for i, r in enumerate(rows):
        for j, v in enumerate(r):
            c = t.cell(i, j); c.text = str(v)
            for p in c.text_frame.paragraphs:
                p.font.size = Pt(size); p.font.bold = (i == 0)
    if col_w:
        for j, cw in enumerate(col_w):
            t.columns[j].width = Inches(cw)


def build(path, sample_id, info: dict):
    """info 키(모두 선택): summary(list[str]), unknown(dict), maps(dict), interface(dict),
    reference(dict), phase(dict)."""
    prs = Presentation(); prs.slide_width = Inches(13.33); prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    s = prs.slides.add_slide(blank); _title(s, f"EDS 후처리 요약 - {sample_id}")
    _bullets(s, info.get("summary", []), y=1.0, h=5.5, size=14)

    u = info.get("unknown")
    if u:
        s = prs.slides.add_slide(blank); _title(s, "미지 신호 스크리닝")
        _img(s, u.get("spectrum_png"), 0.4, 0.9, w=8.2)
        rows = [["E(keV)", "Assign", "SNR", "Status", "Localization"]]
        for p in u["peaks"]:
            if p["status"] != "expected":
                rows.append([f"{p['E_keV']:.2f}", p["best"] or "?", p["snr"], p["status"], p["localization"][:28]])
        _table(s, rows, 8.7, 0.95, 4.4, col_w=[0.6, 0.8, 0.5, 1.0, 1.5], size=8)
        _img(s, u.get("maps_png"), 0.4, 4.2, h=2.8)

    m = info.get("maps")
    if m:
        s = prs.slides.add_slide(blank); _title(s, "원소 맵 (피크 중첩 분리 피팅)")
        _img(s, m.get("grid_png"), 0.4, 0.9, w=8.5)
        _img(s, m.get("rgb_png"), 9.0, 0.9, w=4.0)
        _bullets(s, m.get("notes", []), x=9.0, y=4.9, w=4.0, h=2, size=10)

    it = info.get("interface")
    if it:
        s = prs.slides.add_slide(blank); _title(s, "계면 프로파일 / 층 분석")
        _img(s, it.get("png"), 0.4, 0.9, h=5.6)
        res = it["res"]
        rows = [["Layer", "Thk(nm)", "Dominant", "Composition(at.%)"]]
        for L in res["layers"]:
            comp = " ".join(f"{k.split('_')[0]}{v:.0f}" for k, v in L["composition"].items() if v >= 1)
            rows.append([f"L{L['idx']}{'*' if L['partial'] else ''}", f"{L['thickness']:.1f}",
                         L["dominant"].split("_")[0], comp])
        _table(s, rows, 6.6, 0.95, 6.4, col_w=[0.7, 0.9, 1.0, 3.8], size=9)
        rows = [["IF", "Width 10-90(nm)", "Channel"]] + [
            [f"{i['idx']}", "n/a" if i["width"] != i["width"] else f"{i['width']:.2f}", i["channel"]]
            for i in res["interfaces"]]
        _table(s, rows, 6.6, 4.3, 4.5, col_w=[0.6, 1.8, 2.1], size=9)
        _bullets(s, ["* = ROI 경계에 걸린 부분 층"], x=6.6, y=6.6, w=6, h=0.4, size=9)

    r = info.get("reference")
    if r:
        s = prs.slides.add_slide(blank); _title(s, f"정상 대비 편차 (ref n={r['n_ref']}, |z|>3 플래그)")
        rows = [["Item", "Value", "Ref", "z", "Flag"]]
        flagged = [x for x in r["rows"] if x["flag"]] or r["rows"][:10]
        for x in sorted(flagged, key=lambda x: -abs(x["z"])):
            rows.append([x["item"], f"{x['value']:.2f}", f"{x['ref']:.2f}", f"{x['z']:+.1f}", x["flag"]])
        _table(s, rows, 0.4, 1.0, 9.0, col_w=[3.6, 1.4, 1.4, 1.0, 1.6], size=10, max_rows=18)
        extra = []
        if r["extra_layers"]: extra.append(f"기준에 없는 층: {r['extra_layers']}")
        if r["missing_layers"]: extra.append(f"기준 대비 누락 층: {r['missing_layers']}")
        _bullets(s, extra or ["층 구성 일치"], y=6.6, h=0.6, size=11)

    ph = info.get("phase")
    if ph:
        s = prs.slides.add_slide(blank); _title(s, "비지도 상 분리 (NMF)")
        _img(s, ph.get("png"), 0.4, 0.9, w=12.4)
    prs.save(path)
    return path


def build_from_items(path, sample_id, items):
    """사용자가 '리포트에 추가'한 항목만으로 슬라이드 생성. item: title, png, notes[list], table[rows]"""
    prs = Presentation(); prs.slide_width = Inches(13.33); prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]
    s = prs.slides.add_slide(blank); _title(s, f"EDS 분석 - {sample_id}")
    _bullets(s, [f"항목 {i + 1}: {it['title']}" for i, it in enumerate(items)], y=1.0, h=5.5, size=14)
    for it in items:
        s = prs.slides.add_slide(blank); _title(s, it["title"])
        has_side = bool(it.get("notes") or it.get("table"))
        if it.get("png"):
            _img(s, it["png"], 0.4, 0.9, w=8.3 if has_side else 12.4)
        y = 0.95
        if it.get("table"):
            _table(s, it["table"], 8.9, y, 4.2, size=8, max_rows=16)
            y = 0.95 + 0.26 * min(len(it["table"]), 16) + 0.2
        if it.get("notes"):
            _bullets(s, it["notes"], x=8.9 if it.get("png") else 0.4, y=y, w=4.2 if it.get("png") else 12.5,
                     h=5.5, size=10)
    prs.save(path)
    return path
