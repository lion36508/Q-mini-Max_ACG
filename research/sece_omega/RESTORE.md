# Restoring the SECE-Ω historical source archive

The complete historical package is stored as a single compressed tar archive in this directory.

After downloading it from GitHub, run:

```bash
mkdir -p sece_omega_history
tar -xzf SECE-OMEGA-COMPLETE-HISTORY.tar.gz -C sece_omega_history
```

The archive contains the working source snapshots and artifacts known in the current engineering workspace:
- `sece_work/` — first core source snapshot, test suite and docs;
- `sece_verify_extract/` — extracted v0.1/v0.2 verification source and reports;
- `sece_omega_v03/` — unified v0.3 package;
- `sece_omega_apex/` — Apex package including functional-affect and causal-intervention wiring;
- Colab notebooks and historical math/CPU reports.

Python cache directories and pytest caches are intentionally excluded. No trained checkpoints or private credentials are included.

This archive intentionally preserves multiple development snapshots rather than flattening files with colliding names into one directory. Treat each version folder as a historical snapshot and compare before selecting a production implementation.
