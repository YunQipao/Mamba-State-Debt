# Public content review

The first additional literal scan flagged a pre-existing key-filename exclusion in `.gitignore`, present before Phase3G. An exclusion filename is not private key material, a private path or a server endpoint. The original FAIL report is retained; history and the protective ignore rule were not rewritten.

The final scan retains private-key material/token/private-network patterns, actual private-root literals, forbidden model/data-file and size checks, and scans every reachable Git blob. Bare exclusion filenames are not classified as credentials. See `public-safety-audit-v2.json` and the final pre-push audit receipt.

Content safety and experiment provenance are separate: safe publication does not clear the scientific SOURCE_QUARANTINED record. Experimental integrity remains explicitly PASS_WITH_QUARANTINE, and that auxiliary training record is excluded from scientific comparisons.
