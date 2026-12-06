"""Bounded JSONL replay: last 8 MiB initially, then only appended bytes.

A seek can land inside a record. Discard that fragment through its newline,
including across polls/chunk files. Oversized records are reported, never kept
as an unbounded pending buffer. No transcript-sized read or split is used.
"""
from dataclasses import dataclass

WINDOW = 8 * 1024 * 1024
CHUNK = 64 * 1024


@dataclass
class Tail:
    identity: tuple = ()
    offset: int = 0
    pending: bytes = b''
    skipping: bool = False

    def lines(self, path, carry=b'', *, budget=None):
        stat = path.stat()
        identity = (stat.st_dev, stat.st_ino)
        if self.identity != identity or stat.st_size < self.offset:
            self.identity = identity
            self.offset = max(0, stat.st_size - WINDOW)
            self.pending = carry if self.offset == 0 else b''
            self.skipping = carry is None
            if self.offset:
                with path.open('rb') as stream:
                    stream.seek(self.offset - 1)
                    self.skipping = stream.read(1) != b'\n'
            if self.pending is None:
                self.pending = b''
        elif carry:
            self.pending = carry + self.pending
        with path.open('rb') as stream:
            stream.seek(self.offset)
            # Snapshot EOF so a busy writer cannot keep one poll running forever.
            end = stat.st_size if budget is None else min(stat.st_size, self.offset + budget)
            while self.offset < end:
                part = stream.readline(min(CHUNK, end - self.offset))
                if not part:
                    break
                self.offset += len(part)
                complete = part.endswith(b'\n')
                if self.skipping:
                    self.skipping = not complete
                    continue
                if len(self.pending) + len(part) > WINDOW:
                    self.pending = b''
                    self.skipping = not complete
                    yield None  # explicit oversized-record diagnostic
                    continue
                self.pending += part
                if complete:
                    line, self.pending = self.pending, b''
                    yield line

    def take_pending(self):
        pending = None if self.skipping else self.pending
        self.pending = b''
        return pending
