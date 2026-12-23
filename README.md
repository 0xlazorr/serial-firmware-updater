# serial-firmware-updater

Dual-slot A/B firmware updater with wear-leveled state pages and trial-boot rollback.

## Architecture

Stages chunked START/DATA/END transfers into the inactive NOR flash slot with CRC32 chunk checks, verifies full-image SHA-256 before writing dual redundant state pages, and reverts automatically if trial boots exceed the confirmation threshold.

## Usage & Verification

```bash
pytest -q tests/test_updater.py
```
