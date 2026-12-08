"""Human-readable names for the German Credit (Statlog) fields and their codes (UCI documentation)."""

FEATURE_NAMES = {
    "status": "Checking account status", "duration": "Loan duration (months)",
    "credit_history": "Credit history", "purpose": "Loan purpose", "amount": "Credit amount (INR)",
    "savings": "Savings account / bonds", "employment_duration": "Present employment since",
    "installment_rate": "Instalment rate (% of disposable income)",
    "personal_status_sex": "Personal status and sex", "other_debtors": "Other debtors / guarantors",
    "present_residence": "Years at present residence", "property": "Property",
    "age": "Age (years)", "other_installment_plans": "Other instalment plans", "housing": "Housing",
    "number_credits": "Existing credits at this bank", "job": "Job", "people_liable": "People liable for maintenance",
    "telephone": "Telephone", "foreign_worker": "Foreign worker",
}

CATEGORY_LABELS = {
    "status": {"A11": "Overdrawn (negative balance)", "A12": "Low balance", "A13": "Healthy balance / salary assigned for 1+ year", "A14": "No checking account"},
    "credit_history": {"A30": "No credits taken / all paid back duly", "A31": "All credits at this bank paid back duly",
                       "A32": "Existing credits paid back duly till now", "A33": "Delay in paying off in the past",
                       "A34": "Critical account / other credits existing"},
    "purpose": {"A40": "New car", "A41": "Used car", "A42": "Furniture / equipment", "A43": "Radio / television",
                "A44": "Domestic appliances", "A45": "Repairs", "A46": "Education", "A48": "Retraining",
                "A49": "Business", "A410": "Other"},
    "savings": {"A61": "Very low balance", "A62": "Low balance", "A63": "Moderate balance", "A64": "High balance",
                                "A65": "Unknown / no savings account"},
    "employment_duration": {"A71": "Unemployed", "A72": "< 1 year", "A73": "1 to < 4 years", "A74": "4 to < 7 years", "A75": ">= 7 years"},
    "personal_status_sex": {"A91": "Male: divorced / separated", "A92": "Female: divorced / separated / married",
                            "A93": "Male: single", "A94": "Male: married / widowed"},
    "other_debtors": {"A101": "None", "A102": "Co-applicant", "A103": "Guarantor"},
    "property": {"A121": "Real estate", "A122": "Building society savings / life insurance",
                 "A123": "Car or other", "A124": "Unknown / no property"},
    "other_installment_plans": {"A141": "Bank", "A142": "Stores", "A143": "None"},
    "housing": {"A151": "Rent", "A152": "Own", "A153": "For free"},
    "job": {"A171": "Unemployed / unskilled, non-resident", "A172": "Unskilled, resident",
            "A173": "Skilled employee / official", "A174": "Management / self-employed / highly qualified"},
    "telephone": {"A191": "None", "A192": "Yes, registered"},
    "foreign_worker": {"A201": "Yes", "A202": "No"},
}

# numeric fields: (min, max, default)
NUMERIC_RANGES = {
    "duration": (4, 72, 24), "amount": (100000, 10000000000, 29000000), "installment_rate": (1, 50, 3),
    "present_residence": (1, 4, 2), "age": (18, 80, 35), "number_credits": (1, 4, 1), "people_liable": (1, 2, 1),
}

FORM_ORDER = [
    ("Loan request", ["amount", "duration", "purpose", "installment_rate"]),
    ("Accounts and history", ["status", "savings", "credit_history", "other_installment_plans", "other_debtors"]),
    ("Applicant", ["age", "personal_status_sex", "job", "employment_duration", "foreign_worker", "telephone"]),
    ("Household and assets", ["housing", "present_residence", "property", "number_credits", "people_liable"]),
]


def feature_name(f: str) -> str:
    return FEATURE_NAMES.get(f, f)


def value_label(feature: str, value) -> str:
    m = CATEGORY_LABELS.get(feature)
    if m is None:
        return str(value)
    return m.get(str(value), str(value))


def readable_factors(text: str) -> list[dict]:
    """Turn 'status=A11 (+0.30); duration=36 (+0.41)' into rows with plain-English labels."""
    rows = []
    if not isinstance(text, str) or not text.strip():
        return rows
    for part in text.split("; "):
        try:
            head, shap = part.rsplit(" (", 1)
            feat, val = head.split("=", 1)
            s = float(shap.rstrip(")"))
        except ValueError:
            continue
        rows.append({"Factor": feature_name(feat), "Value": value_label(feat, val),
                     "Effect on risk": "raises risk" if s > 0 else "lowers risk", "Strength (SHAP)": round(s, 2)})
    return rows


# most common answer per field in German Credit: used as the form's starting point
TYPICAL = {"status": "A14", "credit_history": "A32", "purpose": "A43", "savings": "A61", "employment_duration": "A73",
           "personal_status_sex": "A93", "other_debtors": "A101", "property": "A123", "other_installment_plans": "A143",
           "housing": "A152", "job": "A173", "telephone": "A191", "foreign_worker": "A201"}
