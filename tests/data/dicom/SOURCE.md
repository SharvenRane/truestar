# Public DICOM sample files

Used by tests/test_medpath.py. Both are public test images, unchanged, fetched 2026-12-06 from the
pydicom repository (MIT license, https://github.com/pydicom/pydicom, `src/pydicom/data/test_files/`).
pydicom's test file README gives their origin:

| file | what | origin |
|---|---|---|
| CT_small.dcm | CT image, explicit VR little endian, 128 x 128, 16 bit signed | downsized from `CT1_UNC` of the NEMA WG04 public data sets (ftp://medical.nema.org/MEDICAL/Dicom/DataSets/WG04/) |
| MR_small.dcm | MR image, explicit VR little endian, 64 x 64, 16 bit signed | downsized from `MR1_UNC` of the same NEMA WG04 data sets |

No patient data: the NEMA WG04 sets are standard conformance test images. Truestar's reader
(src/truestar/medpath/dicom.py) was written from the DICOM standard text; no pydicom code is used.

sha256 of the files:

| file | sha256 |
|---|---|
| CT_small.dcm | 3dd31e5cc835b3f2cdd46c9da1982f59251e78518fefa8163d914631c66437d6 |
| MR_small.dcm | 3f27d1c22f1a66e80d7bb7c911e8610fd0bb70325a76746a7adb1c0ddefcf2bb |
