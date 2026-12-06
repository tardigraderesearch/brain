"""Defaults for optional fields in brain server payloads."""


def normalize_payload(payload):
    data = dict(payload)
    for key in ('mission', 'usage'):
        if data.get(key) is None:
            data[key] = {}
    for key in ('crons', 'agents', 'events', 'clusters'):
        if data.get(key) is None:
            data[key] = []
    return data
