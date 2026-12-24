"""An Excel file where a person labels messages by typing one digit per row."""

from dataclasses import dataclass
from pathlib import Path

import openpyxl
import pandas as pd
from openpyxl.cell.cell import ILLEGAL_CHARACTERS_RE
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.worksheet.datavalidation import DataValidation

COLORS = {1: "F8CBAD", 2: "E7E6E6", 3: "C6E0B4", 4: "FFE699"}

SENTIMENT_GUIDE = [
    ("إزاي تصنّف؟", None),
    ("في الشيت الأول، اكتب رقم واحد في العمود الأصفر قدام كل رسالة، واضغط Enter.", None),
    ("ممكن تقف في أي وقت: احفظ الملف وكمّل بعدين.", None),
    ("", None),
    ("الرقم", "إمتى تختاره"),
    ("1 = سلبي", "العميل عنده مشكلة، أو زعلان، أو بينتقد. حتى لو بيتكلم بأدب أو بيسأل عن حل."),
    ("2 = محايد", "سؤال أو طلب أو اقتراح أو معلومة، من غير مشكلة ومن غير رأي."),
    ("3 = إيجابي", "شكر أو مدح أو رضا."),
    ("4 = مش واضح", "مش مفهومة، أو رد من موظف الشركة مش من عميل. هنشيلها من الاختبار."),
    ("", None),
    ("مثال (مش من الرسايل)", "الإجابة"),
    ("لو سمحتم طلبي متأخر من امبارح، ممكن تتابعوه؟", "1 (شكوى مؤدبة)"),
    ("السلام عليكم، إيه مواعيد الفرع يوم الجمعة؟ وشكراً", "2 (شكراً هنا مجاملة)"),
    ("ياريت تضيفوا الدفع بالتقسيط", "2 (اقتراح من غير زعل)"),
    ("التطبيق سهل والتوصيل سريع", "3"),
    ("ما شاء الله، ساعتين انتظار بس!", "1 (سخرية)"),
    ("", None),
    ("لو محتار", None),
    ("مدح وشكوى مع بعض: اختار الأقوى. لو متساويين، اختار 1 لأن فيها شكوى محتاجة متابعة.", None),
    ("احكم على الكلام المكتوب بس، وماتخمّنش اللي حصل قبله.", None),
    ("‏USER وURL وNUM وEMAIL مكان بيانات شخصية اتمسحت.", None),
]

DIALECT_GUIDE = [
    ("إزاي تصنّف؟", None),
    ("في الشيت الأول، اكتب رقم واحد في العمود الأصفر قدام كل رسالة، واضغط Enter.", None),
    ("ممكن تقف في أي وقت: احفظ الملف وكمّل بعدين.", None),
    ("", None),
    ("الرقم", "إمتى تختاره"),
    ("1 = مصري", "فيها كلمة مصرية واضحة، زي: مش، عايز، دلوقتي، كده، إزاي، ليه."),
    ("2 = خليجي", "فيها كلمة خليجية أو سعودية واضحة، زي: أبغى، الحين، وش، مو، تكفون."),
    ("3 = فصحى", "جملة كاملة من غير أي كلمة عامية، حتى لو فيها أخطاء إملائية."),
    ("4 = غير كده", "لهجة تانية (شامي، عراقي، مغربي)، أو قصيرة ومش باين، أو خليط متساوي."),
    ("", None),
    ("مثال (مش من الرسايل)", "الإجابة"),
    ("عايز أرجّع المنتج ده إزاي؟", "1"),
    ("أبغى أرجع المنتج، وش الطريقة؟", "2"),
    ("أريد إرجاع المنتج، ما هي الطريقة؟", "3"),
    ("بدي رجّع هالمنتج، شو لازم أعمل؟", "4 (شامي)"),
    ("شكرا", "4 (قصيرة ومش باين)"),
    ("", None),
    ("لو محتار", None),
    ("كلمة عامية واحدة واضحة تكفي، حتى لو باقي الرسالة فصحى.", None),
    ("احكم على الكلام نفسه، مش على اسم الشركة أو البلد.", None),
    ("كلمة مشتركة بين اللهجات (زي: ليش، وين) لوحدها مش دليل. دوّر على كلمة تانية.", None),
]


@dataclass(frozen=True)
class Task:
    answers: dict[int, str | None]  # None: not clear, left out
    names: dict[int, str]
    guide: list[tuple[str, str | None]]


SENTIMENT = Task(
    {1: "negative", 2: "neutral", 3: "positive", 4: None},
    {1: "سلبي", 2: "محايد", 3: "إيجابي", 4: "مش واضح"},
    SENTIMENT_GUIDE,
)
# "other" is a real answer, so that a model does not have to guess on such messages.
DIALECT = Task(
    {1: "egyptian", 2: "gulf", 3: "msa", 4: "other"},
    {1: "مصري", 2: "خليجي", 3: "فصحى", 4: "غير كده"},
    DIALECT_GUIDE,
)

FONT = "Arial"
FIRST_ROW = 3
INPUT_FILL = PatternFill("solid", fgColor="FFFF00")
HEADER_FILL = PatternFill("solid", fgColor="D9E1F2")
THIN = Side(style="thin", color="BFBFBF")
BORDER = Border(left=THIN, right=THIN, top=THIN, bottom=THIN)


def write_sheet(messages: pd.DataFrame, path: Path, task: Task = SENTIMENT) -> None:
    """Write the messages (number, text) for labelling. Never replaces an existing file."""
    if path.exists():
        raise FileExistsError(f"{path} may hold finished labels. Move it away first.")
    book = openpyxl.Workbook()
    _fill_messages(book.active, messages, task)
    _fill_guide(book.create_sheet("التعليمات"), task)
    path.parent.mkdir(parents=True, exist_ok=True)
    book.save(path)


def read_sheet(path: Path, task: Task = SENTIMENT) -> pd.DataFrame:
    """Return number and label of every message, without the ones marked as not clear.

    Labelling may stop early, because the order is random. A message skipped on the way
    is an error: people skip the hard ones, and leaving those out would flatter the model.
    """
    sheet = openpyxl.load_workbook(path, read_only=True).worksheets[0]
    rows = sheet.iter_rows(min_row=FIRST_ROW, max_col=3, values_only=True)
    answers = [(number, answer) for number, _, answer in rows if number is not None]
    answers.sort(key=lambda row: row[0])  # the person may have sorted the sheet
    while answers and answers[-1][1] is None:
        answers.pop()
    if not answers:
        raise ValueError(f"{path} has no answers yet")
    skipped = [number for number, answer in answers if answer is None]
    if skipped:
        raise ValueError(f"These messages were skipped: {skipped}")
    wrong = [number for number, answer in answers if answer not in task.answers]
    if wrong:
        raise ValueError(f"Answers must be 1, 2, 3 or 4. Check messages: {wrong}")
    labels = [(number, task.answers[answer]) for number, answer in answers]
    labels = [(number, label) for number, label in labels if label is not None]
    return pd.DataFrame(labels, columns=["number", "label"])


def _fill_messages(sheet, messages: pd.DataFrame, task: Task) -> None:
    sheet.title = "الرسايل"
    sheet.sheet_view.rightToLeft = True
    last_row = FIRST_ROW + len(messages) - 1
    for column, width in {"A": 8, "B": 95, "C": 13, "D": 14}.items():
        sheet.column_dimensions[column].width = width

    legend = "     ".join(f"{digit} = {name}" for digit, name in task.names.items())
    answers = f"C{FIRST_ROW}:C{last_row}"
    sheet["B1"] = f"اكتب في العمود الأصفر:     {legend}"
    sheet["C1"] = f'=COUNT({answers})&" من {len(messages)}"'
    for cell in (sheet["B1"], sheet["C1"]):
        cell.font = Font(name=FONT, size=13, bold=True)
        cell.alignment = Alignment(horizontal="center", vertical="center")
    sheet.row_dimensions[1].height = 30

    for column, title in enumerate(("رقم", "الرسالة", "التصنيف", "معناه"), start=1):
        cell = sheet.cell(2, column, title)
        cell.font = Font(name=FONT, size=12, bold=True)
        cell.fill, cell.border = HEADER_FILL, BORDER
        cell.alignment = Alignment(horizontal="center")

    names = ",".join(f'"{name}"' for name in task.names.values())
    for row, message in enumerate(messages.itertuples(), start=FIRST_ROW):
        text = ILLEGAL_CHARACTERS_RE.sub("", message.text)
        cells = [sheet.cell(row, 1, message.number), sheet.cell(row, 2, text)]
        cells[1].data_type = "s"  # a message starting with "=" is text, never a formula
        cells += [
            sheet.cell(row, 3),
            sheet.cell(row, 4, f'=IF(C{row}="","",CHOOSE(C{row},{names}))'),
        ]
        for cell in cells:
            cell.font, cell.border = Font(name=FONT, size=13), BORDER
            cell.alignment = Alignment(horizontal="center", vertical="center")
        cells[1].alignment = Alignment(
            horizontal="right", vertical="center", wrap_text=True, readingOrder=2
        )
        cells[2].fill = INPUT_FILL
        sheet.row_dimensions[row].height = 20 * (len(text) // 75 + 1) + 6

    only_digits = DataValidation(type="whole", operator="between", formula1="1", formula2="4")
    only_digits.errorTitle, only_digits.error = "رقم غلط", legend
    only_digits.showErrorMessage = True
    only_digits.add(answers)
    sheet.add_data_validation(only_digits)
    for digit, color in COLORS.items():
        fill = PatternFill("solid", bgColor=color)
        sheet.conditional_formatting.add(answers, CellIsRule("equal", [str(digit)], fill=fill))
    sheet.freeze_panes = f"A{FIRST_ROW}"


def _fill_guide(sheet, task: Task) -> None:
    sheet.sheet_view.rightToLeft = True
    sheet.column_dimensions["A"].width = 60
    sheet.column_dimensions["B"].width = 75
    headings = {"إزاي تصنّف؟", "الرقم", "مثال (مش من الرسايل)", "لو محتار"}
    for row, (first, second) in enumerate(task.guide, start=1):
        for column, text in enumerate((first, second), start=1):
            cell = sheet.cell(row, column, text)
            cell.font = Font(name=FONT, size=13, bold=first in headings)
            wrap = second is not None  # single lines may run over the next column
            cell.alignment = Alignment(
                horizontal="right", vertical="center", wrap_text=wrap, readingOrder=2
            )
