from pathlib import Path

BASE = Path(__file__).resolve().parent
DATA_PATH = BASE / "dataset" / "student-por.csv"
MODELS = BASE / "models"
RESULTS = BASE / "results"

SEED = 42
TARGET = "G3"
EXCLUDE = ["G1", "G2"]
TRAIN_SIZE, VAL_SIZE, TEST_SIZE = 0.70, 0.15, 0.15
BATCH_SIZE, EPOCHS = 32, 100
LEARNING_RATE, DROPOUT, PATIENCE = 0.001, 0.30, 12
SUPPORT_THRESHOLD = 10

FEATURES = {
    "school": "School (GP or MS)", "sex": "Sex", "age": "Age",
    "address": "Home address (U urban, R rural)",
    "famsize": "Family size (LE3: up to 3, GT3: over 3)",
    "Pstatus": "Parents (T together, A apart)",
    "Medu": "Mother's education (0 none to 4 higher)",
    "Fedu": "Father's education (0 none to 4 higher)",
    "Mjob": "Mother's job", "Fjob": "Father's job",
    "reason": "Reason for choosing the school", "guardian": "Guardian",
    "traveltime": "Travel time (1: <15 min to 4: >1 h)",
    "studytime": "Weekly study (1: <2 h, 2: 2-5 h, 3: 5-10 h, 4: >10 h)",
    "failures": "Past class failures", "schoolsup": "Extra school support",
    "famsup": "Family study support", "paid": "Extra paid classes",
    "activities": "Extracurricular activities", "nursery": "Attended nursery",
    "higher": "Wants higher education", "internet": "Internet at home",
    "romantic": "In a relationship",
    "famrel": "Family relationship (1 bad to 5 excellent)",
    "freetime": "Free time (1 low to 5 high)",
    "goout": "Going out (1 low to 5 high)",
    "Dalc": "Workday alcohol use (1 low to 5 high)",
    "Walc": "Weekend alcohol use (1 low to 5 high)",
    "health": "Health (1 bad to 5 very good)", "absences": "School absences",
}
