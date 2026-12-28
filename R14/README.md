# R14 public analysis archive

Blood pressure, antihypertensive targets and knee osteoarthritis

| Package | Purpose | Public run |
| --- | --- | --- |
| [KOA_R14_Sensitivity_Public.zip](KOA_R14_Sensitivity_Public.zip) | Sensitivity analyses accompanying R14 | Refit genetic models, reconstruct matched reference panels and check aggregate spatial results |
| [KOA_R14_Review_Checks_Public.zip](KOA_R14_Review_Checks_Public.zip) | Additional computational checks | Recalculate MR and regional diagnostics and cross-check aggregate ACE results |

The second ZIP is a companion to the first. Its post hoc tests are exploratory. No review correspondence or manuscript files are included.

## Verify and run

Download both ZIP files and [SHA256SUMS](SHA256SUMS) to the same directory. Keep the primary ZIP intact. With Python 3.12 and a suitable shell, run the commands below. On macOS, `shasum -a 256 -c SHA256SUMS` can be used for checksum verification.

```sh
sha256sum -c SHA256SUMS
unzip KOA_R14_Sensitivity_Public.zip
unzip KOA_R14_Review_Checks_Public.zip
python -m pip install -r KOA_R14_Sensitivity_Public/requirements.txt
python KOA_R14_Sensitivity_Public/run.py
python KOA_R14_Review_Checks_Public/run_checks.py KOA_R14_Sensitivity_Public.zip
```

The analysis commands run offline. Each ZIP includes its own file checksums and instructions. The checks package verifies the exact primary ZIP digest before use.

## Scope and citation

The public inputs contain variant-level summary associations, LD correlations, gene-level profiles and group results. There are no patient or donor codes, individual measurements, sample crosswalks or records for individual patient or donor omissions. The optional local mode refits those analyses from three separately prepared files. See README_spatial.md and SOURCES.md inside the primary archive for input definitions, credits and accessions. Keep local data outside this repository.

For reproducible citation, use the GitHub permalink for this R14 directory at the archived commit and identify the relevant ZIP by name and SHA-256. Earlier releases in this repository predate these analyses.
