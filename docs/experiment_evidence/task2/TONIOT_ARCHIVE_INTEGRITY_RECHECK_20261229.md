# ToN-IoT archive integrity recheck — 2026-12-29

## Scope
Read-only inspection of the existing archive:
`C:\NOVEL_IDS_runs\TASK2_ALT_SOURCE_STAGING_20261225\Ton_Iot.zip`
No extraction, modification, model inference, or test-data access was performed.

## Archive identity
- Size: 181,263,971 bytes.
- SHA-256: `f4b2f0e8668527509e01965c3f2ad2947c773d8bbd703f6cf6799593d170763f`
- ZIP integrity check: passed (`ZipFile.testzip()` returned `None`).
- Archive includes an `___All_Errors.txt` download-error summary.

## Relevant member counts
- Actual PCAP/PCAPNG/CAP files: **0**.
- PCAP error-placeholder files (`*.pcap_Error.txt`): **64**.
- Exact `conn.log` files: **0**.
- `conn.log_Error.txt` placeholders: **63**.
- One actual `x509.log` was present, but this is not a substitute for connection logs or packet captures.
- The archive's error summary explicitly lists network Bro `conn.log` and other raw-log files among items not downloaded.

## Disposition
This archive is an incomplete source download and does not contain the ToN-IoT raw packet captures or the matching connection logs required for capture-to-flow provenance. It cannot support a blind whole-capture reservation or Task 9's original ToN-IoT external-test criterion. Do not attempt inference or scoring from this archive as if it contained the missing source data.

## Next action
After the UNSW research systems' announced restoration window (4 January 2027), retry the official ToN-IoT raw network archive through the official dataset page and verify the downloaded archive before extraction. Preserve this archive unchanged as evidence of the incomplete prior download. Do not substitute IoT-23, NF-ToN-IoT, or processed CSVs for the original ToN-IoT raw-capture criterion without a formally approved scope change.
