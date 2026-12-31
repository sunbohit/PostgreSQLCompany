"""Test-only adversarial ``DocumentParserPlugin`` factories for ``IsolatedParserSandbox``."""

from __future__ import annotations

import os
import sys
import time

from pgcompany.contracts.archive import DocumentParserPlugin, ParsedDocumentResult


class _HungParser:
    @property
    def parser_version(self) -> str:
        return "hung-test-v1"

    @property
    def supported_mime_types(self) -> frozenset[str]:
        return frozenset({"text/plain"})

    def parse_bytes(self, data: bytes, *, mime_type: str, filename: str) -> ParsedDocumentResult:
        if filename == "hang.txt":
            time.sleep(60.0)
        text = data.decode("utf-8", errors="replace")
        return ParsedDocumentResult(
            extracted_text=text,
            page_count=1,
            page_offsets=({"page": 1, "char_start": 0, "char_end": len(text)},),
            parser_version=self.parser_version,
        )


class _StderrFloodParser:
    @property
    def parser_version(self) -> str:
        return "stderr-flood-v1"

    @property
    def supported_mime_types(self) -> frozenset[str]:
        return frozenset({"text/plain"})

    def parse_bytes(self, data: bytes, *, mime_type: str, filename: str) -> ParsedDocumentResult:
        # Write 144 KiB of warnings (> OS 64 KiB pipe buffer!) to stderr
        line = "WARNING pdfminer: font metric fallback on glyph table entry\n"
        repeats = (144 * 1024 // len(line)) + 16
        sys.stderr.write(line * repeats)
        sys.stderr.flush()
        text = data.decode("utf-8", errors="replace")
        return ParsedDocumentResult(
            extracted_text=text,
            page_count=1,
            page_offsets=({"page": 1, "char_start": 0, "char_end": len(text)},),
            parser_version=self.parser_version,
        )


class _StdoutPrintParser:
    @property
    def parser_version(self) -> str:
        return "stdout-noisy-v1"

    @property
    def supported_mime_types(self) -> frozenset[str]:
        return frozenset({"text/plain"})

    def parse_bytes(self, data: bytes, *, mime_type: str, filename: str) -> ParsedDocumentResult:
        # Emit both Python print() AND raw OS fd 1 write() to simulate noisy native PDF libs!
        print("PDF library banner notice on Python stdout", flush=True)
        os.write(1, b"C-EXTENSION FD1 BANNER NOTICE\n")
        text = data.decode("utf-8", errors="replace")
        return ParsedDocumentResult(
            extracted_text=text,
            page_count=1,
            page_offsets=({"page": 1, "char_start": 0, "char_end": len(text)},),
            parser_version=self.parser_version,
        )


class _CrashingParser:
    @property
    def parser_version(self) -> str:
        return "crash-test-v1"

    @property
    def supported_mime_types(self) -> frozenset[str]:
        return frozenset({"text/plain"})

    def parse_bytes(self, data: bytes, *, mime_type: str, filename: str) -> ParsedDocumentResult:
        if filename == "segfault.txt":
            os._exit(9)
        text = data.decode("utf-8", errors="replace")
        return ParsedDocumentResult(
            extracted_text=text,
            page_count=1,
            page_offsets=({"page": 1, "char_start": 0, "char_end": len(text)},),
            parser_version=self.parser_version,
        )


def hung_parser_factory() -> DocumentParserPlugin:
    return _HungParser()


def stderr_flood_parser_factory() -> DocumentParserPlugin:
    return _StderrFloodParser()


def stdout_print_parser_factory() -> DocumentParserPlugin:
    print("Import/init banner on stdout before hello handshake!", flush=True)
    return _StdoutPrintParser()


def crashing_parser_factory() -> DocumentParserPlugin:
    return _CrashingParser()
