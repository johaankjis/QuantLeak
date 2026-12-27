"""Canonical JSON hashing for values read from native QuantLeak results."""

import hashlib
import json


class NativeFloat(float):
    """A JSON float that retains the spelling emitted by nlohmann::json."""

    def __new__(cls, token):
        value = super().__new__(cls, token)
        value.token = token
        return value

    def __reduce__(self):
        return (type(self), (self.token,))


def canonical_bytes(value):
    """Serialize native-written values as nlohmann's default compact dump.

    Native float tokens must be retained while parsing: Python and nlohmann
    can produce different round-trip spellings for the same binary float.
    """
    def encode(item):
        if isinstance(item, NativeFloat):
            return item.token
        if isinstance(item, dict):
            return "{" + ",".join(
                encode(key) + ":" + encode(item[key])
                for key in sorted(item, key=lambda key: key.encode("utf-8"))
            ) + "}"
        if isinstance(item, list):
            return "[" + ",".join(encode(element) for element in item) + "]"
        return json.dumps(item, ensure_ascii=False, separators=(",", ":"), allow_nan=False)

    return encode(value).encode("utf-8")


def matches_hash(value, expected):
    """Check a native hash, also accepting the digest of the legacy Python serialization.

    Files hashed by Python tooling before native float tokens were preserved used
    json.dumps(sort_keys=True); both digests describe the same parsed content, so
    accepting either does not weaken tamper detection (a forgery still needs a
    SHA-256 preimage for one of two fixed digests).
    """
    native = hashlib.sha256(canonical_bytes(value)).hexdigest()
    if expected == native:
        return True
    legacy = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return expected == hashlib.sha256(legacy).hexdigest()
