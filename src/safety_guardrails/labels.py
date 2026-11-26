LABELS = (
    "PERSON",
    "LOCATION",
    "STREET",
    "ZIPCODE",
    "EMAIL",
    "PHONE",
    "ID_NUMBER",
    "CREDIT_CARD",
    "IBAN",
    "DATE",
    "AGE",
    "GENDER",
    "TITLE",
    "COMPANY_TERM",
    "JOB_TITLE",
)

KEPT_AS_ATTRIBUTES = frozenset({"AGE", "GENDER", "TITLE"})
MASKED_BY_DEFAULT = frozenset(LABELS) - KEPT_AS_ATTRIBUTES

OPENPII_TO_LABEL = {
    "GIVENNAME": "PERSON",
    "SURNAME": "PERSON",
    "CITY": "LOCATION",
    "STREET": "STREET",
    "BUILDINGNUM": "STREET",
    "ZIPCODE": "ZIPCODE",
    "EMAIL": "EMAIL",
    "TELEPHONENUM": "PHONE",
    "IDCARDNUM": "ID_NUMBER",
    "PASSPORTNUM": "ID_NUMBER",
    "DRIVERLICENSENUM": "ID_NUMBER",
    "SOCIALNUM": "ID_NUMBER",
    "TAXNUM": "ID_NUMBER",
    "CREDITCARDNUMBER": "CREDIT_CARD",
    "DATE": "DATE",
    "AGE": "AGE",
    "GENDER": "GENDER",
    "SEX": "GENDER",
    "TITLE": "TITLE",
}

NER_TO_LABEL = {"PER": "PERSON", "LOC": "LOCATION"}

HONORIFICS = frozenset({"Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "Herr", "Frau"})
