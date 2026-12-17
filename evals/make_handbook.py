"""Build the PDF used by the retrieval evaluation: python evals/make_handbook.py

The company and its policies are fictional. Topics overlap on purpose (several kinds of leave,
several deadlines, several money limits), so retrieval has to tell similar passages apart.
"""
from pathlib import Path

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import PageBreak, Paragraph, SimpleDocTemplate, Spacer

# One topic per page, so a page number is the correct answer to each evaluation question.
PAGES = [
    ("Annual Leave", [
        "Full-time employees receive 24 days of paid annual leave each calendar year. Leave is credited at two days per month, and employees who join mid-year receive a proportional amount.",
        "Requests of up to three days need two working days of warning. Longer absences must be requested at least three weeks ahead so that the team can plan cover.",
        "Up to 10 unused days may be carried forward to the next year. Anything above that lapses on 31 December and is not paid out, except when an employee leaves the company.",
        "Managers may refuse dates that clash with a product launch or quarter close, but must offer an alternative within the same quarter.",
    ]),
    ("Sick Leave", [
        "Employees get 12 days of paid sick leave per year, separate from annual leave. Sick leave does not carry forward.",
        "Tell your manager before 10:00 on the first day you are unwell. A message is enough; a phone call is not required.",
        "A medical certificate is required when an absence lasts longer than two consecutive days. Upload it to the HR portal within a week of returning.",
        "If an illness uses up the full allowance, annual leave can be used next, followed by unpaid leave approved by HR.",
    ]),
    ("Parental Leave", [
        "Birth mothers receive 26 weeks of fully paid leave, of which up to eight weeks may be taken before the due date.",
        "Fathers and non-birth partners receive four weeks of paid leave, to be used within six months of the child's arrival.",
        "Employees who adopt a child under one year old receive 12 weeks of paid leave from the day the child comes home.",
        "Returning parents may work reduced hours for the first month on full pay. Please inform HR of the expected date at least ten weeks ahead.",
    ]),
    ("Hybrid Work", [
        "Employees may work from home up to three days per week with manager approval. Teams choose one shared day when everyone is on site.",
        "Core collaboration hours are 11:00 to 16:00 IST. Outside that window people may arrange their day as they prefer.",
        "Working from another country is allowed for at most 20 days per year and needs approval from HR and the tax team before travel is booked.",
        "New joiners are expected on site every day during their first four weeks.",
    ]),
    ("Resignation and Notice", [
        "The notice period is 30 days for employees below manager level and 60 days for managers and above. It starts on the day written notice is received.",
        "Notice may be bought out at the company's discretion. Unused annual leave can shorten the period only if the manager agrees.",
        "Laptops, access cards and company phones must be returned on the last working day.",
        "Final settlement, including unpaid salary and leave balance, is processed within 45 days of the last working day.",
    ]),
    ("Travel and Expenses", [
        "Book flights through the travel desk. Economy class applies to all journeys under six hours; premium economy is allowed above that.",
        "The hotel limit is INR 7,000 per night in metro cities and INR 4,500 elsewhere. Meals are reimbursed up to INR 1,500 per day while travelling.",
        "Submit claims with receipts within 30 days of the trip. Claims without a receipt are accepted only below INR 300.",
        "Approved claims are paid with the next monthly salary. Alcohol, fines and personal shopping are never reimbursed.",
    ]),
    ("Health Insurance", [
        "The company pays for medical cover of INR 5 lakh per year for each employee, a spouse and up to two children.",
        "Parents can be added during the enrolment window in April. The employee pays the extra premium through monthly salary deductions.",
        "Cashless treatment is available at network hospitals. For other hospitals, pay first and send the bills to the insurer within 15 days of discharge.",
        "Dental work and spectacles are covered up to INR 10,000 per year. Cosmetic treatment is excluded.",
    ]),
    ("Information Security", [
        "Company laptops must use the VPN whenever they connect from outside the office. Public Wi-Fi without it is not permitted.",
        "Passwords must have at least 14 characters and be stored in the approved password manager. Multi-factor sign-in is mandatory for email and source code.",
        "Report a lost or stolen device to the security desk within one hour, at any time of day, so that it can be wiped remotely.",
        "Customer data must never be copied to personal devices, personal email or public AI tools.",
    ]),
    ("Performance and Pay Reviews", [
        "Formal reviews take place twice a year, in April and October. Each combines a self-assessment, peer feedback and a manager summary.",
        "Salary changes are decided in the April cycle only and take effect from 1 May. Employees who joined after 1 January wait for the following year.",
        "Ratings use a four-point scale. Anyone in the lowest band receives a written 90-day improvement plan with fortnightly check-ins.",
        "An employee who disagrees with a rating may appeal to the HR partner within ten working days.",
    ]),
    ("Learning and Development", [
        "Every employee has a learning budget of INR 40,000 per year for courses, books and conferences. Unspent money does not roll over.",
        "Courses above INR 15,000 need manager approval before payment. Certificates earned should be added to the HR portal.",
        "Up to five working days per year may be spent on training without using annual leave.",
        "If the company funds a degree or a course above INR 1 lakh, the employee agrees to stay for 12 months or repay a proportional share.",
    ]),
    ("Workplace Conduct", [
        "Harassment, discrimination and retaliation are not tolerated. Complaints can be made to any manager, to HR, or anonymously through the ethics line.",
        "The internal committee acknowledges each complaint within two working days and aims to finish its investigation within 60 days.",
        "Gifts from vendors worth more than INR 2,000 must be declined or handed to the compliance team.",
        "Paid outside work needs written permission and may not involve a competitor.",
    ]),
    ("Probation and Onboarding", [
        "New employees serve a probation of six months. It may be extended once, by up to three months, with written reasons.",
        "During probation either side may end the contract with 15 days of notice.",
        "A buddy from another team is assigned for the first eight weeks, and the manager holds check-ins after 30, 60 and 90 days.",
        "Employees who refer a candidate receive a bonus of INR 50,000 once that person completes probation.",
    ]),
]


def build(out: Path) -> Path:
    styles = getSampleStyleSheet()
    story = []
    for title, paragraphs in PAGES:
        story.append(Paragraph(title, styles["Heading1"]))
        for text in paragraphs:
            story += [Paragraph(text, styles["BodyText"]), Spacer(1, 8)]
        story.append(PageBreak())
    SimpleDocTemplate(str(out), pagesize=A4, title="Employee Handbook (fictional)").build(story)
    return out


if __name__ == "__main__":
    print("wrote", build(Path(__file__).with_name("handbook.pdf")))
