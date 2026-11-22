# Datasets

Pointer only. **No participant media, manifests or embeddings belong in this repository.**
Real data lives in the owner-approved private root (`PRIVATE_DATASET_ROOT`), outside Git.
See `docs/DATASET_GUIDE.md` and the private manifest schema in the face guide.


# Notes from Lei
gitignored files:       ######### [needed files] #########
+ photo_metadata.private.json
+ session_split_plan.private.json
+ dataset_manifest.private.json     [result from prepare_dataset.py]
+ backup                            [photo folder]
+ raw-data                          [photo folder]
+ raw-neutral                       [photo folder]  [result from prepare_dataset.py]

photo_metadata.private.json:
+ change "camera-alias" to "camera-entry-moto" for those entering on motors...
+ add after line 31 for missing data


prepare_dataset.py:
+ Replace the "consent_id" strings with project's actual signed consent form IDs