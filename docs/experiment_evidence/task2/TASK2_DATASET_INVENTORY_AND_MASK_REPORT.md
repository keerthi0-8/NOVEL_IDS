# Task 2 — consolidated file inventory and split assignment
Date: 2026-12-24

This is an evidence index for the available source and development artifacts. It does not create new model splits or open closed source-test data.

## Inventory
See `TASK2_FILE_INVENTORY_SHA256_20261224.csv` for exact paths, sizes, hashes and roles.
All listed hashes were recomputed during this continuation except the UNSW feature-reference row, whose hash string should be rechecked before using it as a cryptographic reference; the source file is present and previously inventoried.

## Split assignments
See `TASK2_SPLIT_ASSIGNMENTS_20261224.csv`.
- NSL-KDD: train 100,778; validation 25,074; independent test 21,880; full official test reference 22,544.
- UNSW-NB15: train 140,273; validation 32,999; independent test 73,791; full official test reference 82,332. The official test has a material 4,977-row attack_cat conflict issue among feature-overlap groups, documented in the exclusion manifest.
- CIC-IDS2017: 93,407-row development sample. This is not ToN-IoT and not a reserved final external capture split.
- ToN-IoT: 211,043-row processed sample remains unassigned to capture partitions. Duplicate groups are catalogued but do not provide capture identity.

## ToN-IoT feature masks
The frozen project schema contains 78 identities. A strict direct-semantic availability mask was generated for the ToN-IoT sample:
- 5/78 schema identities have a direct source-field counterpart: duration, protocol, service, source-to-destination bytes, destination-to-source bytes.
- Duration's unit remains unspecified in the source documentation; it is present but unit compatibility is unresolved.
- 73/78 identities are not directly available under the frozen identity mapping. Five additional ToN fields are recorded only as group-level candidates, not identity-equivalent slots.
- No null-like values were found in the 44 source columns, so M_miss is zero for all five directly mapped columns across 211,043 rows.
- The exact 78-slot mask is in `TASK2_TON_IOT_78_SLOT_MASK_20261224.csv`; its interpretation and counts are in `TASK2_TON_IOT_78_SLOT_MASK_MANIFEST_20261224.json`.
- The full 44-column mapping ledger is `TASK2_TON_IOT_FEATURE_CANDIDATE_MAP_20261224.csv`.

## External retrieval check
The official UNSW page states that the complete release contains raw network PCAP, Zeek/Bro logs, processed CSVs, feature-description/statistics files, and security-event ground truth with timestamps. These are separate resources, not included in the 44-column local sample. A third-party project points to the historic AARNet CloudStor share, but the user's device could not resolve `cloudstor.aarnet.edu.au` during a direct HEAD request. The UNSW shutdown notice supplied by the user concerns Researcher Profile, Research Pricing Tool, Boris and Bench; it does not establish that the dataset share itself is shut down.
Sources: official UNSW ToN-IoT page https://research.unsw.edu.au/projects/toniot-datasets ; historic CloudStor reference https://cloudstor.aarnet.edu.au/plus/s/ds5zW91vdgjEj9i ; secondary download reference https://github.com/annguyenax/ton-iot-zero-day-ids .

## Status
The local Task 2 inventory, source split evidence, feature candidate mapping, availability/missingness mask and label crosswalk are now documented. The required final ToN-IoT whole-capture reservation remains blocked by missing timestamp/capture provenance. Do not claim Task 2 complete until that external dependency is resolved.
