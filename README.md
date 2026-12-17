# SafeApply: Fake Job Post Checker

SafeApply is a web app that screens job posts for signs of a scam. Paste a job description to get a verdict, a model score and the warning signs behind it. It is built mainly for freshers.

## Features

- **Prediction:** Likely Genuine or Suspicious, with a model suspicion score
- **Rule flags:** upfront fees, OTP or bank detail requests, guaranteed placement and more
- **Highlighting:** risky phrases marked in the pasted post
- **Reasons:** an explanation of what triggered the result
- **Detail extraction:** company, role, salary, location and experience
- **History:** saved in your browser, with filters
- Copy report, fresher safety checklist and dark mode

## Tech stack

- **Model:** scikit-learn (TF-IDF and Logistic Regression)
- **Backend:** Python, Flask
- **Frontend:** HTML, CSS, JavaScript, Bootstrap 5

## How it works

A post is marked **Suspicious** if any of these is true:

1. The model score is 50% or higher.
2. It asks for payment, OTPs or bank details.
3. It triggers two or more rule flags.

## Dataset and results

Trained on the EMSCAD "Real / Fake Job Posting Prediction" dataset from Kaggle. Only about 5% of its posts are fake, so class weights are balanced.

Results for the **fake** class on the test set:

| Precision | Recall | F1-score |
|---|---|---|
|0.68 |0.83 | 0.75 |


## Project structure

```text
├── app.py
├── train.py
├── model.joblib
└── static/
    └── index.html
```

## Limitations

- The result is a warning signal, not proof that a job is real or fake.
- The app does not verify companies or recruiters.
- The training data is several years old and mostly not from India, so newer scams may be missed.
- Rules and detail extraction use pattern matching and can miss or misread wording.
- Very short text does not give a reliable result.

