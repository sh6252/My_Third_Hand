"""שלב 1: הופך כל חוברת PDF לקטעים. אין כאן שום דבר שמותאם לחוברת מסוימת.

הרצה:  python extract.py manual.pdf --device מקרר --model "Samsung RT58"
תוצאה: chunks_manual.jsonl (לתוכנה) ו-chunks_manual.txt (לקריאה שלך)
"""
import argparse
import io
import json
import os
import re
import subprocess
from collections import Counter
from pathlib import Path
from statistics import median

import pymupdf

# התוכנות החיצוניות לא מוגדרות ב-PATH הקבוע, לכן מוסיפים את התיקיות שלהן אם הן קיימות
for folder in (Path(__file__).resolve().parent / "poppler" / "Library" / "bin",
               Path("C:/Program Files/Tesseract-OCR")):
    if folder.is_dir():
        os.environ["PATH"] = f"{folder}{os.pathsep}{os.environ['PATH']}"

JUNK = [r"\b\d{4}-\d{2}-\d{2}\b", r"\b\d{1,2}:\d{2}:\d{2}\b",
             r"^Untitled-\d+.*"]                      # שם קובץ של תוכנת העימוד
MIN_CHUNK = 30                                    # קטע קצר מזה לא עומד בפני עצמו
SHORT_ROW = 100                                   # שורות טבלה קצרות מזה מתאחדות לקטע אחד
MIN_GUTTER = 8                                    # הרווח הקטן ביותר בין שני טורים
COLUMN_FILL = 0.7                                 # שורה בטור ממלאת כמעט את כולו, ותא בטבלה לא
MAX_ROW = 100                                     # המרחק הגדול ביותר בין שני קווים בטבלה
REGION = 10_000                                   # מפריד בין אזורים במיקום לפי סדר הקריאה
OCR_DPI = 300
OCR_MIN_CONFIDENCE = 30                           # מתחת לזה נשמרות רק מילים שנראות אמיתיות


# ---------- קריאה ----------
def pdf_text(path, number, box=None):
    """קורא עמוד, או מלבן בתוכו, משכבת הטקסט של הקובץ."""
    cmd = ["pdftotext", "-enc", "UTF-8", "-cropbox", "-f", str(number), "-l", str(number)]
    if box:
        x0, y0, x1, y1 = (round(v) for v in box)
        cmd += ["-x", str(x0), "-y", str(y0), "-W", str(x1 - x0), "-H", str(y1 - y0)]
    out = subprocess.run(cmd + [path, "-"], capture_output=True, encoding="utf-8", check=True).stdout
    return re.sub("[\u200e\u200f\u202a-\u202e\f]", "", out)


def is_symbol(word):
    """סימן בלי אף אות או ספרה."""
    return not re.search(r"\w", word)


def keep_word(word, confidence):
    """מחליט אם מילה מזיהוי התמונה היא טקסט אמיתי או לכלוך מאיורים ומתבליטים."""
    if re.fullmatch(r"[|*<>\\@©®°&~\[\]—_•]+=?", word):
        return False
    real = len(re.findall("[א-ת]", word)) >= 2 or re.search(r"\d{2}", word)
    return confidence >= OCR_MIN_CONFIDENCE or bool(real)


def trim_symbols(words):
    """מוריד סימנים מקצות השורה. באמצע הם נשארים, כמו ב"חום = חי" או "2 - 3"."""
    while words and is_symbol(words[0][4]) and words[0][4] != "₪":
        words = words[1:]
    while words and is_symbol(words[-1][4]) and words[-1][4] not in ("%", "₪", "."):
        words = words[:-1]
    return words


def ocr_lines(page):
    """זיהוי תמונה (OCR), לחוברות שהטקסט בהן משובש או סרוק.

    מחזיר שורות של מילים, ולכל מילה המיקום שלה בעמוד: (x0, y0, x1, y1, טקסט).
    """
    import pytesseract
    from PIL import Image
    png = page.get_pixmap(dpi=OCR_DPI).tobytes("png")
    data = pytesseract.image_to_data(Image.open(io.BytesIO(png)), lang="heb+eng", config="--psm 4",
                                     output_type=pytesseract.Output.DICT)
    scale = 72 / OCR_DPI                     # מפיקסלים ליחידות של ה-PDF
    lines = {}
    for i, word in enumerate(data["text"]):
        word = re.sub("[\u200e\u200f\u202a-\u202e]", "", word).strip()
        if word and keep_word(word, float(data["conf"][i])):
            x, y = data["left"][i] * scale, data["top"][i] * scale
            w, h = data["width"][i] * scale, data["height"][i] * scale
            key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
            lines.setdefault(key, []).append((x, y, x + w, y + h, word))
    return [trim_symbols(words) for words in lines.values()]


def ocr_text(lines, box=None):
    """מסדר את המילים לפי המיקום: משורה לשורה, ובכל שורה מימין לשמאל."""
    parts = []
    for words in lines:
        if box:                              # רק מילים שהמרכז שלהן בתוך המלבן
            words = [w for w in words if box[0] <= (w[0] + w[2]) / 2 < box[2]
                     and box[1] <= (w[1] + w[3]) / 2 < box[3]]
        if words:
            middles = sorted((w[1] + w[3]) / 2 for w in words)
            parts.append((middles[len(middles) // 2], max(w[2] for w in words),
                          " ".join(w[4] for w in words)))
    rows = []
    for part in sorted(parts):
        if rows and part[0] - rows[-1][0][0] < 5:        # אותו גובה: אותה שורה
            rows[-1].append(part)
        else:
            rows.append([part])
    text = "\n".join(" ".join(p[2] for p in sorted(row, key=lambda p: -p[1])) for row in rows)
    return re.sub("[\u200e\u200f\u202a-\u202e\f]", "", text)


def needs_ocr(path, doc):
    """בודק על כמה עמודים אם שכבת הטקסט אמינה, בהשוואה לזיהוי תמונה."""
    layers = [pdf_text(path, n + 1) for n in range(len(doc))]
    if sum(len(t.strip()) for t in layers) / len(doc) < 100:     # חוברת סרוקה
        return True
    # משווים מספרים בעמודים שיש בהם הכי הרבה ספרות
    sample = sorted(range(len(doc)), key=lambda n: -sum(c.isdigit() for c in layers[n]))[:3]
    found = total = 0
    for n in sample:
        seen = Counter(re.findall(r"\d{2,}|\d\.\d+", ocr_text(ocr_lines(doc[n]))))
        layer = Counter(re.findall(r"\d{2,}|\d\.\d+", layers[n]))
        found += sum((seen & layer).values())
        total += sum(seen.values())
    print(f"התאמת מספרים בין הטקסט לתמונה: {found}/{total}")
    return total > 0 and found / total < 0.85


# ---------- מנגנון הניקוי ----------
def lines_of(text):
    return [l.strip() for l in text.splitlines() if l.strip() not in ("", "•")]


def shape(line):
    """שורה בלי המספרים, כדי ש"עמוד 3" ו"עמוד 4" ייחשבו אותה שורה."""
    return re.sub(r"\s+", "", re.sub(r"\d+", "#", line))      # הרווחים משתנים בין קריאה לקריאה


def repeated_edge_lines(pages):
    """שורות שחוזרות בראש או בתחתית של הרבה עמודים."""
    count = Counter()
    for lines in pages:
        count.update({shape(l) for l in lines[:2] + lines[-4:]})
    # שורה בלי אותיות יכולה להיות תא בטבלה. מספר העמוד עצמו נמחק ב-clean
    return {s for s, n in count.items()
            if n >= max(3, 0.3 * len(pages)) and re.search(r"[^\W\d_]", s)}


def clean(text, repeated, page_number=None):
    """מנקה טקסט. page_number: המספר המודפס, כשהטקסט מגיע לראש העמוד או לתחתיתו."""
    text = re.sub(r" +([.,])(?=[א-ת])", r"\1 ", text)
    keep, lines = [], lines_of(text)
    for i, line in enumerate(lines):
        if shape(line) in repeated:
            continue
        at_edge = i < 2 or i >= len(lines) - 6
        if at_edge and page_number is not None and lone_number(line) == page_number:
            continue
        for pattern in JUNK:
            line = re.sub(pattern, "", line).strip()
        if line:
            keep.append(line)
    return "\n".join(keep)


def lone_number(line):
    """המספר שבשורה, אם אין בה שום דבר אחר חוץ מסימנים. אחרת None."""
    m = re.fullmatch(r"[^\w:\-]{0,8}(\d{1,3})[^\w:\-]{0,8}", line)
    return int(m.group(1)) if m else None


def printed_numbers(pages):
    """מחפש את מספר העמוד שמודפס בתחתית. גם בקובץ שהעמודים בו בסדר הפוך."""
    votes = Counter()
    for i, lines in enumerate(pages, 1):
        for line in lines[-6:]:
            m = re.fullmatch(r"[^\d:\-]{0,8}(\d{1,3})[^\d:\-]{0,8}", line)
            if m:
                n = int(m.group(1))
                votes[(1, n - i)] += 1       # סדר רגיל
                votes[(-1, n + i)] += 1      # סדר הפוך
    if votes:
        (sign, offset), count = votes.most_common(1)[0]
        if count >= 0.5 * len(pages):
            return [sign * i + offset for i in range(1, len(pages) + 1)]
    return list(range(1, len(pages) + 1))    # לא נמצא: מספר העמוד בקובץ


# ---------- כותרות ----------
def text_rows(page, box=None):
    """שורות העמוד, או מלבן בתוכו, עם פרטי הגופן. טקסט מאונך (לשוניות בשוליים) לא נכלל."""
    spans = [s for block in page.get_text("dict")["blocks"] for line in block.get("lines", [])
             if abs(line["dir"][0]) > 0.9 for s in line["spans"] if s["text"].strip()]
    middle = lambda s: (s["bbox"][1] + s["bbox"][3]) / 2
    if box:
        spans = [s for s in spans if box[1] <= middle(s) < box[3]
                 and box[0] <= (s["bbox"][0] + s["bbox"][2]) / 2 < box[2]]
    rows = []
    for s in sorted(spans, key=middle):
        if rows and abs(middle(s) - middle(rows[-1][0])) < 4:
            rows[-1].append(s)
        else:
            rows.append([s])
    return rows


def heading_title(row):
    """מרכיב את נוסח הכותרת מהמילים שבשורה, מימין לשמאל."""
    title, edge = "", None
    for s in sorted(row, key=lambda s: -s["bbox"][2]):
        if edge is not None and edge - s["bbox"][2] > 1.5:       # רווח אמיתי בין מילים
            title += " "
        title += s["text"]
        edge = s["bbox"][0]
    title = re.sub(r"(?<=[א-ת])(?=[A-Za-z])", " ", re.sub(r"\s+", " ", title)).strip(" ,.:*")
    return re.sub(r"^([והבכלמש]) (?=[א-ת]{2})", r"\1", title)     # "ה מיקסר" -> "המיקסר"


def find_headings(page, box=None):
    """מחזיר (גובה עליון, גובה תחתון, גודל, נוסח) לכל כותרת: שורה גדולה ומודגשת משאר העמוד.

    גודל האותיות אמין גם כשהטקסט עצמו משובש. בחוברת סרוקה אין מידע כזה, והרשימה ריקה.
    """
    sizes = Counter()
    for row in text_rows(page):
        for s in row:
            sizes[round(s["size"])] += len(s["text"].strip())
    if not sizes:
        return []
    body = sizes.most_common(1)[0][0]        # הגודל הנפוץ בעמוד: טקסט רגיל
    found = []
    for row in text_rows(page, box):
        text = " ".join(s["text"].strip() for s in row)
        smallest = min(s["size"] for s in row)
        bold = any("bold" in s["font"].lower() for s in row)
        if (smallest >= body + 0.9 and (bold or smallest >= body + 2.5)
                and len(re.findall("[א-ת]", text)) >= 3 and len(text) < 80):
            found.append((min(s["bbox"][1] for s in row), max(s["bbox"][3] for s in row),
                          smallest, heading_title(row)))
    return found


def sections(page, region):
    """מחלק אזור בעמוד למלבנים, אחד לכל נושא. כותרות צמודות נשארות יחד."""
    x0, y0, x1, y1 = region
    cuts, previous = [y0], None
    for top, bottom, _, _ in find_headings(page, region):
        if previous is None or top - previous > 22:
            cuts.append(max(y0, top - 2))
        previous = bottom
    cuts.append(y1)
    return [(x0, a, x1, b) for a, b in zip(cuts, cuts[1:])]


# ---------- טורים ----------
def find_gutter(page, box):
    """מחזיר את אמצע הרווח שבין שני טורים של טקסט רץ, או None כשאין טורים.

    בטור רוב השורות ממלאות את הרוחב. בטבלה התאים קצרים, ולכן היא לא נחשבת לטורים.
    """
    rows = text_rows(page, box)
    spans = sorted((s["bbox"][0], s["bbox"][2]) for row in rows for s in row)
    if not spans:
        return None
    left, right = spans[0][0], max(end for _, end in spans)
    gaps, reached = [], left
    for start, end in spans:
        if start - reached >= MIN_GUTTER and 0.35 < ((start + reached) / 2 - left) / (right - left) < 0.65:
            gaps.append((start - reached, reached, start))
        reached = max(reached, end)
    if not gaps:
        return None
    _, a, b = max(gaps)
    for start, end in ((left, a), (b, right)):
        lines = [(min(s["bbox"][0] for s in side), max(s["bbox"][2] for s in side)) for row in rows
                 if (side := [s for s in row if start <= s["bbox"][0] and s["bbox"][2] <= end])]
        if len(lines) < 2:
            return None
        # הקצה השני בגודלו: שורה אחת חריגה, כמו מספר עמוד בשוליים, לא קובעת את הרוחב
        width = sorted(x for _, x in lines)[-2] - sorted(x for x, _ in lines)[1]
        widths = sorted(b - a for a, b in lines)
        if widths[len(widths) * 3 // 4] < COLUMN_FILL * width:
            return None
    return (a + b) / 2


def full_rules(page):
    """הגבהים של קווים מאוזנים שחוצים את כל רוחב הטקסט."""
    spans = [s["bbox"] for row in text_rows(page) for s in row]
    if not spans:
        return []
    width = max(b[2] for b in spans) - min(b[0] for b in spans)
    lengths = Counter()
    for d in page.get_drawings():
        if d["rect"].height < 2:
            lengths[round(d["rect"].y0)] += d["rect"].width
    return sorted(y for y, length in lengths.items() if length > 0.8 * width)


def ruled_tables(rules):
    """שלושה קווים צפופים או יותר הם טבלה. מחזיר (קו עליון, קו תחתון) לכל אחת."""
    tables, run = [], []
    for y in [*rules, float("inf")]:
        if run and y - run[-1] > MAX_ROW:
            if len(run) >= 3:
                tables.append((run[0], run[-1]))
            run = []
        run.append(y)
    return tables


def heading_breaks(page):
    """הגבהים של כותרות שמתחילות נושא לכל רוחב העמוד.

    כותרת כזו עומדת לבדה בגובה שלה. מתחתיה יש טקסט גם בצד השני, או שהטור שלה נגמר הרבה
    לפני תחתית העמוד (טור שהטקסט ממשיך ממנו לטור הבא מתמלא עד הסוף).
    """
    rows = text_rows(page)
    boxes = [s["bbox"] for row in rows for s in row]
    if not boxes:
        return []
    middle = (min(b[0] for b in boxes) + max(b[2] for b in boxes)) / 2
    pictures = [tuple(i["bbox"]) for i in page.get_image_info()]
    pictures += [tuple(d["rect"]) for d in page.get_drawings() if d["rect"].height >= 2]
    breaks = []
    for x0, x1 in ((0, middle), (middle, page.rect.width)):
        other = [b for b in boxes + pictures if not x0 <= (b[0] + b[2]) / 2 < x1]
        below = [b for b in boxes if not x0 <= (b[0] + b[2]) / 2 < x1]
        own_end = max((b[3] for b in boxes if x0 <= (b[0] + b[2]) / 2 < x1), default=0)
        not_full = own_end < 0.85 * page.rect.height
        for top, bottom, _, _ in find_headings(page, (x0, 0, x1, page.rect.height)):
            alone = not any(b[1] < bottom + 6 and b[3] > top - 6 for b in other)
            if alone and (not_full or any(b[1] > bottom for b in below)):
                breaks.append(top - 2)
    return breaks


def regions(page):
    """מחלק את העמוד לאזורים לפי סדר הקריאה: הטור הימני ואחריו השמאלי.

    עמוד בלי טורים הוא אזור אחד.
    """
    width, height = page.rect.width, page.rect.height
    rules = full_rules(page)
    tables = ruled_tables(rules)
    in_table = lambda y: any(a < y < b for a, b in tables)       # טבלה לא נחתכת באמצע
    cuts = sorted({0, height, *(y for y in rules + heading_breaks(page) if not in_table(y))})
    found, start = [], 0                     # start: תחילת החלק שעוד אין בו טורים
    for y0, y1 in zip(cuts, cuts[1:]):
        gutter = None if (y0, y1) in tables else find_gutter(page, (0, y0, width, y1))
        if gutter:
            if y0 > start:
                found.append((0, start, width, y0))
            found += [(gutter, y0, width, y1), (0, y0, gutter, y1)]
            start = y1
    if start < height:
        found.append((0, start, width, height))
    return found


def headings_in_order(page):
    """הכותרות לפי סדר הקריאה. הגובה כולל את מספר האזור, כדי שאפשר יהיה להשוות."""
    return [(i * REGION + top, bottom, size, title) for i, region in enumerate(regions(page))
            for top, bottom, size, title in find_headings(page, region)]


def join_short(pieces):
    """קטע קצר מדי (למשל כותרת לבדה) מצטרף לקטע שאחריו, ולא נמחק."""
    joined, waiting = [], None
    for top, text in pieces:
        if not text:
            continue
        if waiting:
            top, text = waiting[0], f"{waiting[1]}\n{text}"
            waiting = None
        if len(text) < MIN_CHUNK:
            waiting = (top, text)
        else:
            joined.append((top, text))
    if waiting:
        if joined:
            joined[-1] = (joined[-1][0], f"{joined[-1][1]}\n{waiting[1]}")
        else:
            joined.append(waiting)
    return joined


# ---------- פרקים ----------
def find_chapters(doc, numbers):
    """מחזיר (עמוד, גובה, שם) לכל פרק, לפי סדר העמודים המודפס.

    כותרת של פרק: בגודל הגדול ביותר שחוזר בכמה עמודים, או גדולה ממנו.
    """
    headings = [(number, *h) for number, page in zip(numbers, doc) for h in headings_in_order(page)]
    pages_of = {}
    for number, _, _, size, _ in headings:
        pages_of.setdefault(round(size, 1), set()).add(number)
    common = [size for size, pages in pages_of.items() if len(pages) >= max(2, 0.1 * len(doc))]
    if not common:
        return []
    return sorted((number, top, title) for number, top, _, size, title in headings
                  if size >= max(common) - 0.3)


def first_row_top(page, box_top):
    """הגובה של שורת הטקסט הראשונה מתחת לגובה נתון, באותו אזור."""
    index = int(box_top // REGION)
    tops = [index * REGION + min(s["bbox"][1] for s in row)
            for row in text_rows(page, regions(page)[index])]
    return min((t for t in tops if t >= box_top), default=box_top)


def chapter_at(chapters, number, top):
    """הפרק האחרון שהתחיל עד המקום הזה בחוברת."""
    started = [title for n, y, title in chapters if (n, y) <= (number, top)]
    return started[-1] if started else ""


# ---------- טבלאות ----------
def find_table(page):
    """מחזיר את שורות הטבלה לפי הקווים המצוירים: לכל שורה, תאים מימין לשמאל."""
    rows = {}
    for d in page.get_drawings():
        r = d["rect"]
        if r.width < 2 and r.height > 12:
            rows.setdefault((round(r.y0), round(r.y1)), set()).add(round(r.x0))
    grid = []
    for (y0, y1), xs in sorted(rows.items()):
        xs = sorted(xs)
        if len(xs) >= 3:                     # לפחות שתי עמודות
            grid.append([(a, y0, b, y1) for a, b in zip(xs, xs[1:])][::-1])
    return grid if len(grid) >= 2 else []


def column_names(header_boxes, header, boxes):
    """מתאים לכל תא את הכותרת שמעליו, גם כשכותרת אחת משותפת לכמה עמודות."""
    names = []
    for x0, _, x1, _ in boxes:
        middle = (x0 + x1) / 2
        names.append(next((name for box, name in zip(header_boxes, header)
                           if box[0] <= middle <= box[2]), ""))
    return names


def table_chunks(rows, outside):
    """שורה ארוכה היא קטע בפני עצמו. טבלה של שורות קצרות מתאחדת עם הטקסט שסביבה."""
    lines = [(top, [f"{name}: {cell}" if name else cell for name, cell in row]) for top, row in rows]
    lengths = [sum(len(cell) for _, cell in row) for _, row in rows]
    if len(rows) < 2 or median(lengths) >= SHORT_ROW:
        return outside + [(top, "\n".join(cells)) for top, cells in lines]

    first = rows[0][0]
    above = [part for part in outside if part[0] < first]
    below = [part for part in outside if part[0] >= first]
    table = [", ".join(cells) for _, cells in lines]
    joined = [text for _, text in above] + table
    if below and len(below[0][1]) < SHORT_ROW:           # הערה קצרה, כמו יחידת המידה
        joined.append(below.pop(0)[1])
    return [(above[0][0] if above else first, "\n".join(filter(None, joined)))] + below


def drop_foreign(found):
    """בחוברת שרובה בעברית, מוציא קטעים בשפה אחרת שאין בהם אף אות בעברית."""
    letters = lambda text: sum(ch.isalpha() for ch in text)
    hebrew = lambda text: len(re.findall("[א-ת]", text))
    if sum(hebrew(f[2]) for f in found) < 0.5 * sum(letters(f[2]) for f in found):
        return found
    return [f for f in found if hebrew(f[2]) or letters(f[2]) < 20]


def topics(page):
    """מחזיר (מיקום, מלבנים) לכל נושא. נושא שממשיך לטור הבא הוא כמה מלבנים."""
    found = []
    for i, region in enumerate(regions(page)):
        headings = find_headings(page, region)
        first = min((min(s["bbox"][1] for s in row) for row in text_rows(page, region)), default=None)
        for number, box in enumerate(sections(page, region)):
            if box[3] - box[1] < 1:
                continue
            # אזור שלא מתחיל בכותרת ממשיך את הנושא הקודם
            starts = number > 0 or (headings and first is not None and headings[0][0] <= first + 1)
            if found and not starts:
                found[-1][1].append(box)
            else:
                found.append((i * REGION + box[1], [box]))
    return found


def page_chunks(page, read, repeated, page_number):
    """מחזיר (מיקום, טקסט) לכל קטע בעמוד."""
    grid = find_table(page)
    if not grid:
        parts = topics(page)
        whole = len(parts) == 1 and len(parts[0][1]) == 1

        def cleaned(box):
            edge = box[1] <= 0 or box[3] >= page.rect.height
            return clean(read() if whole else read(box), repeated, page_number if edge else None)

        # תקלות שמסומנות בכותרת "בעיה" הופכות לקטעים נפרדים
        return join_short([(top, piece) for top, boxes in parts for piece in
                           re.split(r"\n(?=בעיה[^א-ת\n]*\n)",
                                    "\n".join(filter(None, map(cleaned, boxes))))])

    top, bottom = grid[0][0][1], max(row[0][3] for row in grid)
    width, height = page.rect.width, page.rect.height
    outside = [(y0, clean(read((0, y0, width, y1)), repeated, page_number))  # טקסט מעל ומתחת לטבלה
               for y0, y1 in ((0, top), (bottom, height)) if y1 - y0 > 10]

    cells = [[clean(read(box), set()).replace("\n", " ") for box in row] for row in grid]
    header, *body = cells                    # השורה הראשונה היא הכותרות
    # תאים מאוחדים גורמים לאותו טקסט ארוך לחזור בכמה שורות. אז הטבלה לא אמינה
    long_cells = [c[:80] for row in body for c in row if len(c) > 80]
    if len(long_cells) != len(set(long_cells)) or any(len(h) > 60 for h in header):
        return [(0, clean(read(), repeated, page_number))]
    rows = []
    for boxes, row in zip(grid[1:], body):
        if sum(bool(c) for c in row) >= 2:
            names = column_names(grid[0], header, boxes)
            rows.append((boxes[0][1], [(name, cell) for name, cell in zip(names, row) if cell]))
    return table_chunks(rows, outside)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pdf")
    parser.add_argument("--device", required=True)   # יגיע מטופס ההעלאה
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    with pymupdf.open(args.pdf) as doc:
        use_ocr = needs_ocr(args.pdf, doc)
        print("קוראים בעזרת זיהוי תמונה" if use_ocr else "קוראים את הטקסט ישירות")

        # כל עמוד עובר זיהוי פעם אחת, והחלוקה למלבנים נעשית לפי מיקום המילים
        scanned = [ocr_lines(page) for page in doc] if use_ocr else []

        def reader(number):
            if use_ocr:
                return lambda box=None: ocr_text(scanned[number - 1], box)
            return lambda box=None: pdf_text(args.pdf, number, box)

        full = [reader(n)() for n in range(1, len(doc) + 1)]
        pages = [lines_of(t) for t in full]
        repeated = repeated_edge_lines(pages)
        numbers = printed_numbers(pages)

        found = []                           # (מספר עמוד, גובה בעמוד, טקסט)
        for n, page in enumerate(doc, 1):
            read = reader(n)
            cached = lambda box=None, n=n, read=read: full[n - 1] if box is None else read(box)
            for top, text in page_chunks(page, cached, repeated, numbers[n - 1]):
                if len(text) >= MIN_CHUNK:
                    found.append((numbers[n - 1], first_row_top(page, top), text))

        found = drop_foreign(found)
        # פרק שהעמוד שלו ריק (כמו "תזכירים") לא נמשך לעמודים שאחריו
        full_pages = {number for number, _, _ in found}
        chapters = [(n, top, title if n in full_pages else "")
                    for n, top, title in find_chapters(doc, numbers)]

    chunks = [{"device": args.device, "model": args.model,
               "chapter": chapter_at(chapters, number, top), "page": number, "text": text}
              for number, top, text in sorted(found, key=lambda f: f[0])]
    name = f"chunks_{Path(args.pdf).stem}"
    with open(name + ".jsonl", "w", encoding="utf-8") as out:
        for c in chunks:
            out.write(json.dumps(c, ensure_ascii=False) + "\n")
    with open(name + ".txt", "w", encoding="utf-8") as out:
        for i, c in enumerate(chunks, 1):
            out.write(f"===== קטע {i} | עמוד {c['page']} | {c['chapter'] or 'ללא פרק'} =====\n{c['text']}\n\n")
    print(f"נשמרו {len(chunks)} קטעים ב-{name}.txt")


if __name__ == "__main__":
    main()
