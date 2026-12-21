from pathlib import Path

from docx import Document
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

OUT = Path("sample_docs")
OUT.mkdir(exist_ok=True)


def make_docx() -> None:
    doc = Document()
    doc.add_heading("Employee Onboarding Guide", level=1)
    doc.add_paragraph("Welcome to Acme Corp. This guide covers your first week.")
    doc.add_heading("Equipment", level=2)
    doc.add_paragraph(
        "Request your laptop through the IT portal before your start date."
    )
    table = doc.add_table(rows=3, cols=2)
    rows = [
        ("Item", "Delivery time"),
        ("Laptop", "3 business days"),
        ("Security badge", "1 business day"),
    ]
    for row, (a, b) in zip(table.rows, rows):
        row.cells[0].text, row.cells[1].text = a, b
    doc.add_heading("Remote Work", level=2)
    doc.add_paragraph(
        "Employees may work remotely up to 3 days per week. Core hours are 10:00 to 16:00."
    )
    doc.save(OUT / "onboarding_guide.docx")


def make_pdf() -> None:
    c = canvas.Canvas(str(OUT / "expense_policy.pdf"), pagesize=A4)
    page1 = [
        "Acme Corp Expense Reimbursement Policy",
        "1. Meals are reimbursed up to $40 per day while travelling.",
        "2. Receipts must be submitted within 30 days of the expense.",
    ]
    page2 = [
        "3. Any single expense above $200 requires prior manager approval.",
        "4. Alcohol is never reimbursable.",
    ]
    for lines in (page1, page2):
        y = 800
        for line in lines:
            c.drawString(60, y, line)
            y -= 24
        c.showPage()
    c.save()


if __name__ == "__main__":
    make_docx()
    make_pdf()
    print("Sample documents created in", OUT.resolve())
