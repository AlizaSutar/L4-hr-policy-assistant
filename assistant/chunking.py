"""Split the handbook by its own structure: one chunk per numbered section, with its chapter for context."""
from __future__ import annotations

import re
from dataclasses import dataclass, field

SECTION_RE = re.compile(r"^###\s+((?:[A-Z]\.\d+|\d+\.\d+))\s+(.*)$")
CHAPTER_RE = re.compile(r"^##\s+(.*)$")


@dataclass
class Chunk:
    number: str            # "4.2"
    title: str             # "Earned leave"
    chapter: str           # "4. Kinds of leave"
    lines: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"{self.number} {self.title}"

    @property
    def body(self) -> str:
        return "\n".join(self.lines).strip()

    @property
    def superseded(self) -> bool:
        """Appendix A holds old policies that must never be used as an answer."""
        return self.number.startswith("A.")


def split_into_chunks(markdown: str) -> list[Chunk]:
    """Walk the handbook line by line, starting a new chunk at every '### x.y Title' heading."""
    chunks: list[Chunk] = []
    chapter = ""
    current: Chunk | None = None
    for line in markdown.replace("\r\n", "\n").split("\n"):
        section = SECTION_RE.match(line)
        if section:
            current = Chunk(section.group(1), section.group(2).strip(), chapter)
            chunks.append(current)
            continue
        chapter_match = CHAPTER_RE.match(line)
        if chapter_match:
            chapter = chapter_match.group(1).strip()
            current = None          # chapter intro text is not an answer source
            continue
        if current is not None:
            current.lines.append(line)
    return chunks
