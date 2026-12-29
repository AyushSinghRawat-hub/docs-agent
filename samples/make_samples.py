# /// script
# requires-python = ">=3.11"
# dependencies = ["reportlab", "python-docx", "python-pptx"]
# ///
"""Create the sample documents. The company, its products and all numbers are invented.

Run: uv run samples/make_samples.py
"""

from pathlib import Path

import docx
from pptx import Presentation
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table

HERE = Path(__file__).parent


def make_datasheet() -> None:
    """A PDF with specification tables, one of them with a header over two lines."""
    styles = getSampleStyleSheet()

    def text(content: str, style: str = "BodyText") -> Paragraph:
        return Paragraph(content, styles[style])

    grid = [("GRID", (0, 0), (-1, -1), 0.5, colors.grey), ("FONTSIZE", (0, 0), (-1, -1), 9)]
    header = [("BACKGROUND", (0, 0), (-1, 0), colors.lightgrey)]
    story = [
        text("Brellin B-Series Coffee Machines", "Title"),
        text("The B-Series is a family of three bean-to-cup machines for offices. All models share the same "
             "grinder, the same water filter and the same touch display. They differ in tank size, boiler power "
             "and the number of cups they can make per hour."),
        text("Features", "Heading2"),
        text("Ceramic grinder with 8 levels. Automatic rinsing after 30 minutes without use. "
             "Drinks can be started from a phone over Bluetooth."),
        PageBreak(),
        text("Technical data", "Heading1"),
        Table([["Mains voltage", "220 to 240 V, 50 Hz"], ["Standby power", "0.4 W"],
               ["Pump pressure", "15 bar"], ["Noise while grinding", "62 dB(A)"],
               ["Bean container", "750 g"], ["Room temperature", "5 to 35 °C"]],
              colWidths=[160, 260], style=grid),
        Spacer(1, 24),
        text("Models", "Heading1"),
        Table([["Model", "Water\ntank", "Boiler\npower", "Cups per hour\nwith coffee", "Cups per hour\nwith milk",
                "Weight"],
               ["B-100", "2.5 l", "1450 W", "40", "22", "9.8 kg"],
               ["B-200", "4 l", "1800 W", "75", "41", "12.4 kg"],
               ["B-300", "8 l", "2700 W", "130", "68", "18.1 kg"]],
              colWidths=[60, 60, 70, 95, 95, 65], style=grid + header),
        PageBreak(),
        text("Care and service", "Heading1"),
        text("Remove the scale every 3 months, or every 600 cups if this comes first. Use only descaling liquid "
             "based on citric acid. Vinegar damages the seals. Replace the water filter every 2 months."),
        text("The warranty is 3 years for the machine and 5 years for the grinder. It does not cover damage by "
             "scale. The machines are made for indoor use. Our service partners repair every model for at least "
             "10 years after the end of its production, and spare parts are available for the same time. Old "
             "machines are taken back free of charge and recycled."),
        text("Spare parts and repairs: repairs@brellin.example. Orders: orders@brellin.example."),
    ]  # fmt: skip
    SimpleDocTemplate(str(HERE / "coffee-machine-datasheet.pdf"), pagesize=A4, invariant=1).build(story)


def make_handbook() -> None:
    """A Word file with headings on two levels and a table."""
    d = docx.Document()
    d.add_heading("Brellin Employee Handbook", 0)
    d.add_heading("Working time", 1)
    d.add_heading("Hours", 2)
    d.add_paragraph(
        "A full-time week has 38 hours. Everyone is expected to be reachable between 10:00 and 15:00."
    )
    d.add_heading("Working from home", 2)
    d.add_paragraph("Employees can work from home up to 3 days a week. Tuesday is the common office day.")
    d.add_heading("Leave", 1)
    d.add_heading("Annual leave", 2)
    d.add_paragraph(
        "Every employee has 28 days of paid leave per year. Up to 5 unused days can be moved to the next year "
        "and must be taken by the end of March."
    )
    d.add_heading("Parental leave", 2)
    d.add_paragraph("Parents receive full pay for the first 16 weeks after the birth or adoption of a child.")
    d.add_heading("Travel", 1)
    d.add_heading("Daily allowance", 2)
    d.add_paragraph(
        "The allowance covers meals. Hotels are booked by the travel desk and paid by the company."
    )
    table = d.add_table(4, 3)
    rows = [("Region", "Half day", "Full day"), ("Domestic", "14 euros", "28 euros"),
            ("Europe", "21 euros", "42 euros"), ("Other countries", "30 euros", "60 euros")]  # fmt: skip
    for row, values in zip(table.rows, rows, strict=True):
        for cell, value in zip(row.cells, values, strict=True):
            cell.text = value
    d.add_heading("Expenses", 2)
    d.add_paragraph("Send receipts within 30 days. Amounts above 250 euros need approval by a manager first.")
    d.save(HERE / "employee-handbook.docx")


def make_slides() -> None:
    """A short presentation."""
    p = Presentation()
    slides = [
        ("B-Series launch plan", ["Status for the sales team", "Presented by Ilse Varga"]),
        ("Schedule", ["Pilot with 12 customers starts in March", "Sales start in Germany on 4 May",
                      "Sales start in France and Spain in September"]),
        ("Prices", ["B-100: 890 euros", "B-200: 1,340 euros", "B-300: 2,150 euros",
                    "Launch discount of 10 percent until the end of June"]),
        ("What the pilot customers liked", ["Quiet grinder", "Large water tank of the B-300",
                                            "Starting drinks from the phone"]),
        ("Open risks", ["The display supplier delivers three weeks late",
                        "The French manual is not translated yet"]),
    ]  # fmt: skip
    for title, lines in slides:
        slide = p.slides.add_slide(p.slide_layouts[1])
        slide.shapes.title.text = title
        slide.placeholders[1].text = "\n".join(lines)
    p.save(HERE / "launch-plan.pptx")


if __name__ == "__main__":
    make_datasheet()
    make_handbook()
    make_slides()
