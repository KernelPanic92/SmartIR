"""Structural checks for the Galletti WI-12-H climate codebook (no swing).

The codebook targets Galletti WI12H / AYWI12H units controlled by a Broadlink
IR blaster.  It describes power, operation mode, fan mode and target
temperature only: the vane/swing feature is deliberately not advertised, so
Home Assistant never exposes a swing control for this device.

The captured remote sends a full state frame on every key press and uses a
separate discrete frame to toggle the vane.  The swing-enabled variant of this
codebook stored both frames per mode/fan/temperature leaf; the recorded pairs
showed that the stop and swing branches share the same first (state) frame and
differ only in the trailing toggle frame.  This codebook keeps exactly that
first state frame once, so the resulting tree has the operation mode -> fan
mode -> temperature -> Base64 string shape expected by
custom_components/smartir/climate.py when ``swingModes`` is absent.

These tests do not need Home Assistant: they reproduce the permissive Base64
decoding used by homeassistant.components.broadlink.helpers.data_packet
(HA 2026.11.3) and then validate the Broadlink IR container and the
Midea-family 48-bit frames carried inside it.
"""

from __future__ import annotations

import base64
import hashlib
import json
import re
import unittest
from pathlib import Path

CODEBOOK = Path(__file__).resolve().parents[1] / "codes" / "climate" / "9021.json"
B64_RE = re.compile(r"^[A-Za-z0-9+/]*={0,2}$")

# SHA-256 of the flattened eco subtrees and of the complete command tree,
# computed from the captured swing-enabled source tree by taking
# stop[temperature][0] for every mode/fan/temperature leaf.  Pinning the whole
# tree guarantees that no state payload was rewritten, reordered or dropped.
ECO_DIGEST = "284a7bc16c9a05e41140719919dc774f8bf38c75f021cc3e7077dd52918037ad"
TREE_DIGEST = "d727470bd2515f2ce5fba274b53cd8617c964e1e9cb2bc3385c9319e235ccfdb"


def load_commands():
    with CODEBOOK.open(encoding="utf-8") as handle:
        return json.load(handle)


def iter_payloads(node, path=()):
    if isinstance(node, str):
        yield path, node
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from iter_payloads(value, path + (index,))
    elif isinstance(node, dict):
        for key, value in node.items():
            yield from iter_payloads(value, path + (key,))


def iter_keys(node, path=()):
    if isinstance(node, dict):
        for key, value in node.items():
            yield path + (key,)
            yield from iter_keys(value, path + (key,))
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from iter_keys(value, path + (index,))


def ha_decode(value: str) -> bytes:
    """Mirror HA's data_packet(): pad to a multiple of four, then decode."""
    extra = len(value) % 4
    if extra:
        value += "=" * (4 - extra)
    return base64.b64decode(value)


def frames(packet: bytes):
    """Return the repeated 48-bit frames of a Broadlink IR packet.

    Broadlink stores mark/space durations as bytes of 32.84 us, MSB-first.
    The Midea-family frame is six bytes transmitted LSB-first, so bits are
    collected in on-air order and grouped into six bytes here.
    """
    assert packet[:2] == b"\x26\x00"
    assert packet[-3:] == b"\x00\x0d\x05"
    durations = list(packet[4:-3])
    bits = []
    found = []
    index = 0
    while index + 1 < len(durations):
        mark, space = durations[index], durations[index + 1]
        index += 2
        if mark > 80:  # header mark/space pair
            continue
        if space > 80:  # stop mark followed by the inter-frame gap
            continue
        bits.append("0" if space < 30 else "1")
        if len(bits) == 48:
            found.append(
                bytes(
                    int("".join(bits[offset : offset + 8])[::-1], 2)
                    for offset in range(0, 48, 8)
                )
            )
            bits = []
    return found


class GallettiCodebookTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load_commands()
        cls.commands = cls.data["commands"]
        cls.payloads = list(iter_payloads(cls.commands))

    def test_no_swing_metadata_declared(self):
        self.assertNotIn("swingModes", self.data)
        self.assertNotIn("swingCommandIsToggle", self.data)
        for path in iter_keys(self.commands):
            with self.subTest(path=path):
                self.assertNotIn("swing", str(path).lower())

    def test_payload_count(self):
        # One "off" command plus 5 operation modes x 5 fan modes
        # x 14 temperatures (17..30).
        self.assertEqual(len(self.payloads), 1 + 5 * 5 * 14)

    def test_all_payloads_are_canonical_base64(self):
        for path, value in self.payloads:
            with self.subTest(path=path):
                self.assertIsInstance(value, str)
                self.assertRegex(value, B64_RE)
                self.assertEqual(len(value) % 4, 0)
                decoded = base64.b64decode(value, validate=True)
                self.assertEqual(base64.b64encode(decoded).decode("ascii"), value)

    def test_all_payloads_decode_with_ha_helper(self):
        for path, value in self.payloads:
            with self.subTest(path=path):
                self.assertTrue(ha_decode(value))

    def test_broadlink_container(self):
        for path, value in self.payloads:
            packet = ha_decode(value)
            with self.subTest(path=path):
                self.assertIn(len(packet), (206, 306))
                self.assertEqual(packet[:2], b"\x26\x00")
                self.assertEqual(
                    int.from_bytes(packet[2:4], "little"), len(packet) - 4
                )
                self.assertEqual(packet[-3:], b"\x00\x0d\x05")

    def test_midea_family_frames(self):
        three_frame_packets = 0
        for path, value in self.payloads:
            packet_frames = frames(ha_decode(value))
            with self.subTest(path=path):
                self.assertIn(len(packet_frames), (2, 3))
                if len(packet_frames) == 3:
                    three_frame_packets += 1
                # Every packet ends with two identical copies of the state
                # frame.  Eco packets in auto/cool/heat prepend the special
                # eco command frame, which is not a state frame.
                self.assertEqual(packet_frames[-1], packet_frames[-2])
                for frame in packet_frames:
                    self.assertEqual(len(frame), 6)
                    # Bytes are collected in on-air (LSB-first) order, so the
                    # static Midea header reads 4D B2, not B2 4D.
                    self.assertEqual(frame[:2], b"\x4d\xb2")
                    self.assertEqual(frame[3], frame[2] ^ 0xFF)
                    checksum = 0
                    for byte in frame:
                        checksum ^= byte
                    self.assertEqual(checksum, 0xFF)
        # 3 operation modes x 14 temperatures of eco fan packets carry the
        # extra eco frame; every other payload is a plain two-frame state.
        self.assertEqual(three_frame_packets, 3 * 14)

    def test_eco_frames_are_untouched(self):
        eco = {
            mode: self.commands[mode]["eco"]
            for mode in self.data["operationModes"]
        }
        digest = hashlib.sha256(
            json.dumps(eco, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        self.assertEqual(digest, ECO_DIGEST)

    def test_state_payloads_match_captured_first_frames(self):
        """Every leaf is the first captured state frame, byte for byte.

        The source tree stored [state_frame, vane_toggle_frame] per leaf, with
        an identical state frame for the stop and swing branches.  Flattening
        to stop[temperature][0] must reproduce the captured tree exactly.
        """
        digest = hashlib.sha256(
            json.dumps(self.commands, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()
        self.assertEqual(digest, TREE_DIGEST)

    def test_command_tree_matches_declared_capabilities(self):
        commands = self.commands
        self.assertIsInstance(commands["off"], str)
        self.assertEqual(set(commands) - {"off"}, set(self.data["operationModes"]))
        self.assertEqual(
            self.data["operationModes"], ["auto", "cool", "heat", "dry", "fan_only"]
        )
        self.assertEqual(
            self.data["fanModes"], ["auto", "low", "mid", "high", "eco"]
        )
        self.assertEqual(self.data["minTemperature"], 17)
        self.assertEqual(self.data["maxTemperature"], 30)
        for mode in self.data["operationModes"]:
            self.assertEqual(set(commands[mode]), set(self.data["fanModes"]))
            for fan in self.data["fanModes"]:
                temperatures = {int(value) for value in commands[mode][fan]}
                self.assertEqual(
                    temperatures,
                    set(
                        range(
                            self.data["minTemperature"],
                            self.data["maxTemperature"] + 1,
                        )
                    ),
                )
                for temperature in commands[mode][fan].values():
                    # Upstream climate.py dispatches
                    # commands[mode][fan][temperature] directly when the
                    # codebook has no swingModes; a list here would be a bug.
                    self.assertIsInstance(temperature, str)


if __name__ == "__main__":
    unittest.main()
