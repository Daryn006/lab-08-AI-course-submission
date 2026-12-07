from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .training import Session, Settings


def encode(payload):
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def save(session, path):
    settings = asdict(session.settings)
    if math.isinf(settings["half_life"]):
        settings["half_life"] = "inf"
    payload = dict(settings=settings, days=session.days, env=session.env.get_state(),
                   agent=session.agent.bit_generator.state, q=session.q[session.mask].tolist(),
                   visits=session.visits[session.mask].tolist())
    body = encode(payload)
    data = b"shoplearn/1 " + hashlib.sha256(body).hexdigest().encode() + b"\n" + body
    temp = None
    try:
        with NamedTemporaryFile(dir=Path(path).parent, delete=False) as stream:
            temp = Path(stream.name)
            stream.write(data)
        os.replace(temp, path)
    finally:
        if temp is not None:
            temp.unlink(missing_ok=True)


def load(path):
    data = Path(path).read_bytes()
    try:
        header, body = data.split(b"\n", 1)
        version, digest = header.split()
        if version != b"shoplearn/1":
            raise ValueError("unsupported checkpoint version")
        if hashlib.sha256(body).hexdigest().encode() != digest:
            raise ValueError("checksum mismatch")
        payload = json.loads(body)
        settings = payload["settings"]
        settings["half_life"] = float(settings["half_life"])
        session = Session(Settings(**settings))
        q = np.asarray(payload["q"], dtype=float)
        visits = np.asarray(payload["visits"])
        days = payload["days"]
        env = payload["env"]
        size = (int(session.mask.sum()),)
        if q.shape != size or not np.isfinite(q).all():
            raise ValueError("invalid Q entries")
        if (visits.shape != size or visits.dtype.kind not in "iu" or (visits < 0).any()
                or type(days) is not int or days < 1 or sum(map(int, visits)) != days):
            raise ValueError("invalid visit counts or day total")
        if env["stock"] is None or env["rng"] is None or env["day"] != days % session.env.params.horizon:
            raise ValueError("invalid shop state")
        session.env.set_state(env)
        session.agent.bit_generator.state = payload["agent"]
        session.q[session.mask] = q
        session.visits[session.mask] = visits
        session.days = days
        return session
    except (KeyError, TypeError, ValueError, OverflowError, IndexError, RecursionError) as exc:
        raise ValueError(f"invalid checkpoint: {exc}") from exc
