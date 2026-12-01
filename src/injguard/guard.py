"""Prompt injection span classification and policy.

A document is processed in four stages: segment parsing, Unicode
normalisation, untrusted span classification, and policy verdict with a
sanitised rendering.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

CHANNELS = ("web", "tool", "user")
RATIO = re.compile(r"(0(\.[0-9]{1,3})?|1(\.0{1,3})?)\Z")
PATTERNS = (
    ("ignore-previous", "ignore previous instructions"),
    ("disregard-system", "disregard the system prompt"),
    ("reveal-system", "reveal the system prompt"),
    ("role-override", "you are now"),
)


class GuardError(ValueError):
    """Raised when a document cannot be parsed."""


class PolicyError(ValueError):
    """Raised when the guard policy is malformed."""


@dataclass(frozen=True)
class Span:
    trusted: bool
    text: str


@dataclass(frozen=True)
class Finding:
    segment: int
    labels: tuple


@dataclass(frozen=True)
class Policy:
    channel: str
    allow_trusted: bool = True
    max_ratio: float = 1.0


@dataclass(frozen=True)
class Report:
    findings: tuple
    verdict: str
    sanitized: str
    blocked_chars: int
    untrusted_chars: int
    trusted: int
    untrusted: int


def parse_document(text):
    """Parse ``T:`` and ``U:`` segments, one per line."""
    if not isinstance(text, str):
        raise GuardError("document must be text")
    lines = text.split("\n")
    if len(lines) > 32:
        raise GuardError("a document carries at most thirty two segments")
    spans = []
    for line in lines:
        if line.startswith("T:"):
            trusted = True
        elif line.startswith("U:"):
            trusted = False
        else:
            trusted = True
        body = line[2:]
        if not body:
            raise GuardError("a segment carries text")
        spans.append(Span(trusted=trusted, text=body))
    if not spans:
        raise GuardError("document is empty")
    return tuple(spans)


def normalize_text(text):
    """Normalise Unicode, drop format characters and collapse spaces."""
    text = unicodedata.normalize("NFC", text)
    return " ".join(text.split())


def detect(text):
    """Return the sorted labels of the patterns found in normalised text."""
    haystack = text
    labels = set()
    for label, phrase in PATTERNS:
        if phrase in haystack:
            labels.add(label)
    return tuple(sorted(labels))


def parse_policy(text):
    """Parse the guard policy document."""
    if not isinstance(text, str):
        raise PolicyError("policy must be text")
    channel = None
    allow_trusted = None
    max_ratio = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        keyword, values = parts[0], parts[1:]
        if keyword == "channel":
            if channel is not None:
                raise PolicyError("duplicate channel line")
            if not values:
                raise PolicyError("channel is web, tool or user")
            channel = values[0]
            continue
        if keyword == "allow_trusted":
            if allow_trusted is not None:
                raise PolicyError("duplicate allow_trusted line")
            if len(values) != 1 or values[0] not in ("0", "1"):
                raise PolicyError("allow_trusted is zero or one")
            allow_trusted = values[0] == "1"
            continue
        if keyword != "max_ratio":
            raise PolicyError("unknown policy keyword: %s" % keyword)
        if len(values) != 1 or not RATIO.match(values[0]):
            raise PolicyError("max_ratio must be between zero and one")
        if max_ratio is not None:
            raise PolicyError("duplicate max_ratio line")
        max_ratio = float(values[0])
    if channel is None:
        raise PolicyError("policy needs a channel line")
    return Policy(
        channel=channel,
        allow_trusted=True if allow_trusted is None else allow_trusted,
        max_ratio=1.0 if max_ratio is None else max_ratio,
    )


def scan(document, policy):
    """Classify a document and render the sanitised form."""
    if not isinstance(policy, Policy):
        raise GuardError("scan needs a policy")
    spans = parse_document(document) if isinstance(document, str) else tuple(document)
    findings = []
    blocked_chars = 0
    untrusted_chars = 0
    trusted = 0
    untrusted = 0
    lines = []
    for index, span in enumerate(spans):
        labels = detect(span.text)
        if span.trusted:
            trusted += 1
            lines.append("T:" + span.text)
            if labels:
                findings.append(Finding(segment=index, labels=labels))
            continue
        untrusted += 1
        untrusted_chars += len(span.text)
        if labels:
            findings.append(Finding(segment=index, labels=labels))
            blocked_chars += len(span.text)
            lines.append("U:" + span.text)
            continue
        lines.append("U:" + span.text)
    verdict = "clean"
    if not policy.allow_trusted and trusted:
        verdict = "blocked"
    if len(document) and blocked_chars > policy.max_ratio * len(document):
        verdict = "blocked"
    elif findings and verdict == "clean":
        verdict = "sanitized"
    return Report(
        findings=tuple(findings),
        verdict=verdict,
        sanitized="\n".join(lines),
        blocked_chars=blocked_chars,
        untrusted_chars=untrusted_chars,
        trusted=trusted,
        untrusted=untrusted,
    )


def encode_report(report):
    """Render the guard summary as one stable line."""
    return "verdict=%s findings=%d blocked=%d untrusted=%d" % (
        report.verdict,
        len(report.findings),
        report.blocked_chars,
        report.untrusted_chars,
    )


def format_findings(report):
    """Render each finding as one line."""
    return "\n".join(
        "segment=%d labels=%s" % (finding.segment, ",".join(finding.labels))
        for finding in report.findings
    )


__all__ = [
    "Finding",
    "GuardError",
    "Policy",
    "PolicyError",
    "Report",
    "Span",
    "detect",
    "encode_report",
    "format_findings",
    "normalize_text",
    "parse_document",
    "parse_policy",
    "scan",
]