# Hybrid Super-Brain tokenized training-data format

This format is for the experimental 10M prototype only. It does not bundle a corpus,
download data or grant redistribution rights. Use an appropriately licensed,
privacy-reviewed dataset and keep its original source records outside this repository
unless redistribution is explicitly permitted.

## Required files

A run directory contains:

- manifest.json
- a tokenizer artifact such as tokenizer.json
- train.jsonl
- validation.jsonl
- test.jsonl

The version-2 manifest fingerprints each artifact and records dataset provenance. It requires three disjoint document-level splits: training, validation (for checkpoint selection) and test (evaluated once after training):

~~~json
{
  "schema_version": 2,
  "vocab_size": 6144,
  "pad_token_id": 0,
  "dataset": {
    "name": "YOUR_DATASET_NAME",
    "source": "canonical source URL or repository",
    "revision": "immutable release, commit or snapshot",
    "license": "exact license identifier",
    "retrieval_date": "2026-12-12",
    "privacy_review": "describe screening and outcome",
    "split_method": "document-level disjoint split method"
  },
  "tokenizer": {
    "path": "tokenizer.json",
    "sha256": "64 lowercase hexadecimal characters"
  },
  "files": {
    "train": {
      "path": "train.jsonl",
      "sha256": "64 lowercase hexadecimal characters"
    },
    "validation": {
      "path": "validation.jsonl",
      "sha256": "64 lowercase hexadecimal characters"
    },
    "test": {
      "path": "test.jsonl",
      "sha256": "64 lowercase hexadecimal characters"
    }
  }
}
~~~

The hash placeholders above are not valid values; replace them with SHA-256 values
computed from the exact files. Training refuses missing files or hash mismatches, and it rejects any document_id that overlaps between train, validation and test.

## JSONL records

One line represents one complete document or conversation group:

~~~json
{"document_id":"opaque-stable-id-001","token_ids":[101,42,73,19,88,102]}
~~~

document_id must be a non-empty stable identifier and unique within each split.
The train, validation and test document-ID sets must be pairwise disjoint. Avoid placing personal
identifiers in document IDs; use opaque IDs.

All token IDs must be integers in [0, vocab_size). Each document is chunked
independently; chunks overlap by one token for shifted next-token prediction. Short
final chunks are padded with pad_token_id, and padded labels use -100 so they do
not contribute to cross-entropy. No block crosses a document boundary.

## Required preprocessing controls

Before producing this format:

1. Record original dataset name, source, immutable revision, license and retrieval date.
2. Screen for private conversations, personal data, secrets and restricted content.
3. Deduplicate before splitting. Split by document/conversation/source group, never by
   random token chunks. Verify no document_id overlap across train and validation.
4. Keep test data separate from training and validation. The prototype manifest in
   schema version 1 does not load the test split; record it in the experiment report.
5. Train the tokenizer only on the approved training partition or use a documented
   fixed tokenizer. Hash the exact tokenizer artifact and ensure vocab_size agrees.
6. Store the exact source/processing fingerprints outside the model checkpoint too.

The prototype trainer only guarantees reproducible loading of these pre-tokenized
files. It does not guarantee correct extraction, language balance, absence of
contamination, factual truth, or dataset legality. Review the manifest and source
material before training.
