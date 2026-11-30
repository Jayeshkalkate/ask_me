# Ask Me extraction evaluation

No accuracy percentage is published by default. Run evaluation only after you
have manually labelled a representative set for each document type.

1. Upload representative samples through Ask Me and wait for extraction.
2. Review each extraction against the original document.
3. Create a JSONL file with one line per document (keep it private; it can
   contain personal identifiers):

```json
{"document_id": 12, "doc_type": "passport", "expected_fields": {"Full Name": "Example Person", "Passport Number": "A1234567", "Date of Birth": "01/02/1990"}}
{"document_id": 17, "doc_type": "aadhaar_card", "expected_fields": {"Full Name": "Example Person", "Aadhaar Number": "XXXX-XXXX-1234"}}
```

4. Run:

```bash
python manage.py evaluate_extraction evaluation/my_labelled_set.jsonl --output evaluation/report.json
```

The report includes exact-match field accuracy and whole-document exact-match
rate per document type. It ignores blank expected fields. It is not a substitute
for checking field-specific formats, OCR quality, or demographic bias. Do not
commit personal documents or real labelled data to a public repository.

`labelled_set.template.jsonl` contains a safe placeholder. It is not a real
benchmark and must not be reported as a measured score.
