"""Generate a small sample HR policy PDF to try DocChat on: python sample_docs/make_sample.py"""
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas

PAGES = [
    ("Acme Corp Employee Handbook - Leave Policy",
     ["Full-time employees receive 24 days of paid annual leave each calendar year.",
      "Unused annual leave of up to 10 days may be carried forward to the next year.",
      "Sick leave is separate: employees get 12 days of paid sick leave per year.",
      "A medical certificate is required for sick leave longer than 2 consecutive days."]),
    ("Work From Home and Hybrid Work",
     ["Employees may work from home up to 3 days per week with manager approval.",
      "Core collaboration hours are 11:00 to 16:00 IST on working days.",
      "Company laptops must use the VPN when connecting from outside the office."]),
    ("Resignation and Notice Period",
     ["The notice period for resignation is 30 days for employees below manager level.",
      "Managers and above serve a notice period of 60 days.",
      "The notice period may be bought out at the company's discretion.",
      "Final settlement is processed within 45 days of the last working day."]),
]


def main() -> None:
    out = Path(__file__).with_name("leave_policy.pdf")
    pdf = canvas.Canvas(str(out), pagesize=A4)
    for title, lines in PAGES:
        pdf.setFont("Helvetica-Bold", 15)
        pdf.drawString(60, 780, title)
        pdf.setFont("Helvetica", 11)
        for i, line in enumerate(lines):
            pdf.drawString(60, 745 - i * 22, line)
        pdf.showPage()
    pdf.save()
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
