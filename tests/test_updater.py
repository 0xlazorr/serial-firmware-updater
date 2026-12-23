"""Tests for Serial Firmware Updater With Rollback."""

import hashlib
import sys
import zlib
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from updater import (
    FirmwareUpdater,
    FlashMemory,
    PowerCutError,
    host_transfer_with_retries,
)


def test_flash_bounds_and_alignment():
    flash = FlashMemory(size=1024, page_size=256)
    with pytest.raises(ValueError):
        flash.erase_page(128)
    with pytest.raises(ValueError):
        flash.write(2, b"ABCD")
    with pytest.raises(ValueError):
        flash.write(1024, b"ABCD")


def test_chunked_protocol_cable_unplug_duplicates_and_out_of_order():
    flash = FlashMemory()
    up = FirmwareUpdater(flash)
    v1 = b"FW_V1_OK" * 64  # 512 bytes
    flash.write(up.slot_offsets[0], v1)
    up.save_state(active_slot=0, trial=False, boot_count=0)

    v2 = b"FW_V2_OK" * 96  # 768 bytes (3 chunks of 256B)
    # Simulate cable unplug dropping attempt #2 and #5
    host_transfer_with_retries(up, v2, link_drop_predicate=lambda n: n in (2, 5))
    assert up.boot() == 1
    up.confirm()
    assert up.load_state() == (1, False, 0)

    # Test out-of-order and duplicate chunk handling explicitly
    assert up.handle_start(512) == "ACK"
    c0 = b"AAAA" * 64
    c1 = b"BBBB" * 64
    assert up.handle_data(256, c1, zlib.crc32(c1)) == "NACK:OFFSET:0"
    assert up.handle_data(0, c0, zlib.crc32(c0)) == "ACK"
    assert up.handle_data(0, c0, zlib.crc32(c0)) == "ACK:DUP"


def test_corrupt_download_rejected_and_trial_rollback():
    flash = FlashMemory()
    up = FirmwareUpdater(flash)
    up.save_state(active_slot=1, trial=False, boot_count=0)

    bad_img = b"ABCD" * 16
    with pytest.raises(ValueError, match="SHA-256"):
        up.stage_update(bad_img, hashlib.sha256(b"other").digest())
    assert up.load_state()[0] == 1

    good_img = b"NEWFW123" * 8
    target = up.stage_update(good_img, hashlib.sha256(good_img).digest())
    assert target == 0

    # 3 unconfirmed trial boots of slot 0 -> 4th boot automatically reverts to slot 1
    assert up.boot() == 0
    assert up.boot() == 0
    assert up.boot() == 0
    assert up.boot() == 1


def test_exhaustive_power_loss_at_every_flash_step():
    """Cut power at every single flash erase/write step during an update from active Slot 1 -> Slot 0.

    In every single power-cut scenario, rebooting must run a valid complete firmware image!
    """
    v1_img = b"VALID_SLOT1_FIRMWARE_IMAGE__" * 16  # 448 bytes
    v2_img = b"NEW_SLOT0_FIRMWARE_CANDIDATE" * 16  # 448 bytes
    v2_hash = hashlib.sha256(v2_img).digest()

    for cut_step in range(1, 160):
        flash = FlashMemory()
        up = FirmwareUpdater(flash)
        # Provision valid confirmed firmware in Slot 1
        flash.write(up.slot_offsets[1], v1_img)
        up.save_state(active_slot=1, trial=False, boot_count=0)

        flash.ops_count = 0
        flash.fail_at_op = cut_step
        completed = False
        try:
            up.stage_update(v2_img, v2_hash)
            completed = True
        except PowerCutError:
            pass

        # Disable fault injection to simulate power restored on reboot
        flash.fail_at_op = None
        booted_slot = up.boot()
        booted_bytes = flash.read(up.slot_offsets[booted_slot], len(v1_img))

        if completed:
            assert booted_slot == 0 and booted_bytes == v2_img
        else:
            # Must NEVER boot a half-erased Slot 0; must either boot intact Slot 1 or verified Slot 0
            assert (booted_slot == 1 and booted_bytes == v1_img) or (
                booted_slot == 0 and booted_bytes == v2_img
            )
