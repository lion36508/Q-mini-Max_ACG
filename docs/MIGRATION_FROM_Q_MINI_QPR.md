# Migration from Q-mini_QPR to Q-mini Max

## Migration record

- **Source:** [lion36508/Q-mini_QPR](https://github.com/lion36508/Q-mini_QPR)
- **Source commit:** `bd89ae3d9e3ef87dc6dda347b70f436f77188ff1`
- **Destination:** [lion36508/Q-mini-Max_ACG](https://github.com/lion36508/Q-mini-Max_ACG)
- **Destination migration branch:** `migration/qpr-to-qmini-max`
- **Policy:** copy active tracked source files; keep the source repository unchanged.

## What is included

The migration copies the active working tree from the source snapshot, including:
- repository governance, CI, license and security/contribution material;
- benchmark helpers and all five Colab notebooks;
- the active `docs/` reference set;
- the independent `models/QZ1-V2/` package, documents and tests;
- active `scripts/`, `src/qmini/`, `src/qz1/`, `src/qz1_training/` and `src/qz1_simulation/`;
- all active top-level tests.

The source's `README.md`, `pyproject.toml` and `CONTRIBUTING.md` are replaced with Q-mini Max-specific versions. New first-model specification, migration ledger and roadmap documents are added.

## What is intentionally not copied

The nested `models/QZ1-V1-FROZEN/` tree is a full duplicate of the legacy root tree. It is intentionally excluded to avoid storing a second copy of the same active source and tests. The small `models/QZ1-V1-FROZEN-SNAPSHOT.md` record remains as historical context. The authoritative old repository remains available at the source URL above.

This is a source-tree migration, not a Git-history rewrite: original commit history, branches, pull requests, issues and Actions run history remain in Q-mini_QPR. Each migrated file should be treated as part of the source snapshot identified above.

## Compatibility and ownership rules

- Preserve imported package namespaces (`qmini`, `qz1`, `qz1_training`, `qz1_v2`) until a tested migration is prepared.
- Do not mix QZ1 V1 and V2 checkpoints or codebooks by path or tensor shape alone.
- Do not silently convert QZ1's five-symbol codebook into the alternate EVO proposal codebook.
- Keep the old Q-mini_QPR repository available as an upstream reference; do not delete, archive or rewrite it as part of this migration.
- The Q-mini Max 50M EVO-Core specification is new design documentation. It does not assert that the existing QZ1 reference model has become a 50M integrated model.

## Post-migration verification

After the tree is committed:
1. compare destination file paths and sizes with the active source snapshot;
2. run the repository CI and unit tests on supported Python versions;
3. install base and optional dependencies in clean environments;
4. inspect notebooks and data-import scripts before execution;
5. update any hard-coded upstream links and project naming that would confuse contributors;
6. create architecture decision records for every component selected for the 50M graph.

A successful file transfer is not the same as a passing test suite, a completed model implementation or a trained checkpoint.
