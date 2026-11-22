# Notes from Lei:
Following files are synthetic files for testing:
+ tests/fixtures/bad_path_escape.json
+ tests/fixtures/bad_duplicate_id.json
+ tests/fixtures/bad_unapproved_usage.json
+ tests/fixtures/bad_split_leakage.json
+ tests/fixtures/bad_u007_split.json

How to test for bad data:
1. run: python -m tests.test_validate_dataset
2. [PASSED] means the error was caught