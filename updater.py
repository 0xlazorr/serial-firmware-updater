"""A/B Serial Firmware Updater with NOR flash simulation, chunked protocol FSM,
dual wear-leveled state pages, trial-boot rollback, and power-loss fault injection.
"""

import hashlib
import hmac
import struct
import zlib
from dataclasses import dataclass
from enum import Enum, auto
from typing import Callable

CHUNK_SIZE = 256
MAX_TRIAL_BOOTS = 3

# State record: generation(u32) | active_slot(u8) | trial_flag(u8) | boot_count(u16) | crc32(u32)
STATE_BODY_FMT = ">IBBH"
STATE_FMT = ">IBBHI"
STATE_SIZE = struct.calcsize(STATE_FMT)


class PowerCutError(RuntimeError):
    """Simulated sudden power loss during flash erase or write."""


class TransferState(Enum):
    IDLE = auto()
    RECEIVING = auto()
    VERIFIED = auto()
    ABORTED = auto()


TRANSFER_TRANSITIONS: dict[TransferState, frozenset[TransferState]] = {
    TransferState.IDLE: frozenset({TransferState.RECEIVING, TransferState.ABORTED}),
    TransferState.RECEIVING: frozenset({TransferState.RECEIVING, TransferState.VERIFIED, TransferState.ABORTED}),
    TransferState.VERIFIED: frozenset({TransferState.IDLE, TransferState.RECEIVING}),
    TransferState.ABORTED: frozenset({TransferState.IDLE, TransferState.RECEIVING}),
}


@dataclass(frozen=True)
class BootStateRecord:
    generation: int
    active_slot: int
    trial: bool
    boot_count: int


class FlashMemory:
    """Simulated NOR flash: erase sets page bytes to 0xFF; 4-byte aligned writes clear bits (AND)."""

    def __init__(self, size: int = 8192, page_size: int = 256) -> None:
        if size <= 0 or page_size <= 0 or size % page_size != 0:
            raise ValueError("Flash size must be a positive multiple of page_size")
        self.size = size
        self.page_size = page_size
        self.mem = bytearray(b"\xff" * size)
        self.ops_count = 0
        self.fail_at_op: int | None = None

    def _tick_op(self) -> None:
        self.ops_count += 1
        if self.fail_at_op is not None and self.ops_count >= self.fail_at_op:
            raise PowerCutError(f"Power lost at flash operation #{self.ops_count}")

    def erase_page(self, offset: int) -> None:
        if offset < 0 or offset + self.page_size > self.size:
            raise ValueError("Erase offset out of flash bounds")
        if offset % self.page_size != 0:
            raise ValueError("Unaligned erase offset")
        self._tick_op()
        self.mem[offset : offset + self.page_size] = b"\xff" * self.page_size

    def write(self, offset: int, data: bytes) -> None:
        if offset < 0 or offset + len(data) > self.size:
            raise ValueError("Write out of flash bounds")
        if offset % 4 != 0 or len(data) % 4 != 0:
            raise ValueError("Unaligned flash write (must be 4-byte aligned)")
        for word_off in range(0, len(data), 4):
            self._tick_op()
            for j in range(4):
                self.mem[offset + word_off + j] &= data[word_off + j]

    def read(self, offset: int, length: int) -> bytes:
        if offset < 0 or length < 0 or offset + length > self.size:
            raise ValueError("Read out of flash bounds")
        return bytes(self.mem[offset : offset + length])


class FirmwareUpdater:
    """Bootloader + A/B firmware updater with dual redundant state pages."""

    def __init__(self, flash: FlashMemory) -> None:
        self.flash = flash
        self.slot_size = 2048
        self.slot_offsets = {0: 0, 1: 2048}
        self.state_pages = (4096, 4096 + flash.page_size)

        self.transfer_state = TransferState.IDLE
        self._staging_slot: int | None = None
        self._expected_size: int = 0
        self._written_offset: int = 0

    def _set_transfer_state(self, next_state: TransferState) -> None:
        if next_state not in TRANSFER_TRANSITIONS[self.transfer_state]:
            raise RuntimeError(f"Illegal transfer transition: {self.transfer_state} -> {next_state}")
        self.transfer_state = next_state

    def _parse_state_page(self, page_offset: int) -> BootStateRecord | None:
        raw = self.flash.read(page_offset, STATE_SIZE)
        gen, active, trial, count, crc = struct.unpack(STATE_FMT, raw)
        calc_crc = zlib.crc32(raw[: STATE_SIZE - 4]) & 0xFFFFFFFF
        if calc_crc != crc or active not in (0, 1) or trial not in (0, 1):
            return None
        return BootStateRecord(generation=gen, active_slot=active, trial=bool(trial), boot_count=count)

    def load_state_record(self) -> BootStateRecord:
        candidates = [
            rec for off in self.state_pages if (rec := self._parse_state_page(off)) is not None
        ]
        if not candidates:
            return BootStateRecord(generation=0, active_slot=0, trial=False, boot_count=0)
        return max(candidates, key=lambda r: r.generation)

    def load_state(self) -> tuple[int, bool, int]:
        rec = self.load_state_record()
        return rec.active_slot, rec.trial, rec.boot_count

    def save_state(self, active_slot: int, trial: bool, boot_count: int) -> None:
        """Write new state to the older/invalid state page first so power loss never destroys both."""
        rec_a = self._parse_state_page(self.state_pages[0])
        rec_b = self._parse_state_page(self.state_pages[1])

        if rec_a is None and rec_b is None:
            target_off = self.state_pages[0]
            next_gen = 1
        elif rec_a is None:
            assert rec_b is not None
            target_off = self.state_pages[0]
            next_gen = rec_b.generation + 1
        elif rec_b is None:
            target_off = self.state_pages[1]
            next_gen = rec_a.generation + 1
        elif rec_a.generation <= rec_b.generation:
            target_off = self.state_pages[0]
            next_gen = rec_b.generation + 1
        else:
            target_off = self.state_pages[1]
            next_gen = rec_a.generation + 1

        self.flash.erase_page(target_off)
        body = struct.pack(STATE_BODY_FMT, next_gen, active_slot, 1 if trial else 0, boot_count)
        crc = zlib.crc32(body) & 0xFFFFFFFF
        self.flash.write(target_off, body + struct.pack(">I", crc))

    # --- Chunked Serial Protocol: START / DATA / END ---
    def handle_start(self, image_size: int, version: int = 1) -> str:
        if image_size <= 0 or image_size > self.slot_size or image_size % 4 != 0 or version <= 0:
            self._set_transfer_state(TransferState.ABORTED)
            return "NACK:INVALID_SIZE"

        active, _, _ = self.load_state()
        self._staging_slot = 1 - active
        base = self.slot_offsets[self._staging_slot]
        for off in range(0, self.slot_size, self.flash.page_size):
            self.flash.erase_page(base + off)

        self._expected_size = image_size
        self._written_offset = 0
        self._set_transfer_state(TransferState.RECEIVING)
        return "ACK"

    def handle_data(self, offset: int, chunk: bytes, crc32: int) -> str:
        if self.transfer_state != TransferState.RECEIVING or self._staging_slot is None:
            return "NACK:BAD_STATE"
        if (zlib.crc32(chunk) & 0xFFFFFFFF) != (crc32 & 0xFFFFFFFF):
            return "NACK:CRC"
        if len(chunk) == 0 or len(chunk) > CHUNK_SIZE or len(chunk) % 4 != 0:
            return "NACK:CHUNK_ALIGN"

        # Duplicate chunk (already written due to lost ACK on cable) -> idempotent ACK
        if offset < self._written_offset and offset + len(chunk) <= self._written_offset:
            base = self.slot_offsets[self._staging_slot]
            if self.flash.read(base + offset, len(chunk)) == chunk:
                return "ACK:DUP"
            return "NACK:CONFLICT"

        # Out-of-order future chunk -> reject with expected offset so host resends in order
        if offset != self._written_offset:
            return f"NACK:OFFSET:{self._written_offset}"
        if offset + len(chunk) > self._expected_size:
            return "NACK:OVERFLOW"

        base = self.slot_offsets[self._staging_slot]
        self.flash.write(base + offset, chunk)
        self._written_offset += len(chunk)
        return "ACK"

    def handle_end(self, expected_sha256: bytes) -> str:
        if self.transfer_state != TransferState.RECEIVING or self._staging_slot is None:
            return "NACK:BAD_STATE"
        if self._written_offset != self._expected_size:
            self._set_transfer_state(TransferState.ABORTED)
            return "NACK:INCOMPLETE"

        base = self.slot_offsets[self._staging_slot]
        written = self.flash.read(base, self._expected_size)
        actual_hash = hashlib.sha256(written).digest()
        if not hmac.compare_digest(actual_hash, expected_sha256):
            self._set_transfer_state(TransferState.ABORTED)
            return "NACK:HASH"

        self.save_state(self._staging_slot, trial=True, boot_count=0)
        self._set_transfer_state(TransferState.VERIFIED)
        return "ACK"

    def stage_update(self, image: bytes, expected_sha256: bytes) -> int:
        """High-level helper staging an update across the chunked protocol."""
        resp = self.handle_start(len(image), version=1)
        if not resp.startswith("ACK"):
            raise ValueError(f"START failed: {resp}")
        for off in range(0, len(image), CHUNK_SIZE):
            chunk = image[off : off + CHUNK_SIZE]
            crc = zlib.crc32(chunk) & 0xFFFFFFFF
            d_resp = self.handle_data(off, chunk, crc)
            if not d_resp.startswith("ACK"):
                raise ValueError(f"DATA failed: {d_resp}")
        e_resp = self.handle_end(expected_sha256)
        if not e_resp.startswith("ACK"):
            raise ValueError(f"Image SHA-256 verification failed ({e_resp}); not activating")
        assert self._staging_slot is not None
        return self._staging_slot

    def boot(self) -> int:
        active, trial, count = self.load_state()
        if trial:
            if count >= MAX_TRIAL_BOOTS:
                reverted = 1 - active
                self.save_state(reverted, trial=False, boot_count=0)
                return reverted
            self.save_state(active, trial=True, boot_count=count + 1)
        return active

    def confirm(self) -> None:
        active, trial, _ = self.load_state()
        if trial:
            self.save_state(active, trial=False, boot_count=0)


def host_transfer_with_retries(
    updater: FirmwareUpdater,
    image: bytes,
    link_drop_predicate: Callable[[int], bool] | None = None,
    max_retries: int = 5,
) -> None:
    """Host chunked sender with ACK/NACK verification and automatic retries over lossy cable."""
    if updater.handle_start(len(image)) != "ACK":
        raise RuntimeError("Device rejected START")

    attempt_no = 0
    for off in range(0, len(image), CHUNK_SIZE):
        chunk = image[off : off + CHUNK_SIZE]
        crc = zlib.crc32(chunk) & 0xFFFFFFFF
        for retry in range(max_retries):
            attempt_no += 1
            if link_drop_predicate and link_drop_predicate(attempt_no):
                continue  # Simulated cable unplug / lost packet
            reply = updater.handle_data(off, chunk, crc)
            if reply.startswith("ACK"):
                break
        else:
            raise RuntimeError(f"Chunk at offset {off} failed after {max_retries} retries")

    digest = hashlib.sha256(image).digest()
    if updater.handle_end(digest) != "ACK":
        raise RuntimeError("Device rejected END verification")
