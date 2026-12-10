"""Datasets for CONNECT tutorials.

`load_pmsp` gives the training words and test sets of Plaut, McClelland, Seidenberg and Patterson (1996). The files
belong to David Plaut and are not distributed with CONNECT: the first call downloads them from his website
(https://www.cnbc.cmu.edu/~plaut/xerion/) and keeps a copy in a local folder.
"""

from __future__ import annotations

import gzip
import io
import os
import tarfile
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import torch

__all__ = ["WordSet", "PMSP", "load_pmsp", "PMSP_URL"]

PMSP_URL = "https://www.cnbc.cmu.edu/~plaut/xerion/xerion-3.1-nets-share.tar.gz"
_PMSP_FILES = {  # name in the returned PMSP object: file in the archive
    "words": "SM-nsyl",
    "taraban": "taraban-nsyl",
    "glushko": "glushkoNW-nsyl",
    "besner": "besnerNW-nsyl",
    "surface": "surface-nsyl",
}
N_GRAPHEMES, N_PHONEMES = 105, 61


@dataclass
class WordSet:
    """A list of letter strings, with their orthographic input patterns and phonological targets.

    Attributes:
        words: the spellings, e.g. 'ache'.
        pronunciations: the pronunciations in PMSP's phoneme alphabet, e.g. 'Ak'. For nonwords this is the pronunciation
            given by grapheme-phoneme rules; PMSP also accepted some other pronunciations as correct.
        frequency: the frequency value in the pattern file (1 for nonwords).
        types: the item type in the pattern file: '#' for an ordinary word, otherwise a code such as 'H-E' (high
            frequency exception) in the Taraban and McClelland set, or 'homg' for a homograph (a word with two
            pronunciations, which appears twice).
        orthography: tensor (items, 105), 1 for each grapheme unit that is on.
        phonology: tensor (items, 61), 1 for each phoneme unit that is on.
    """

    words: list[str]
    pronunciations: list[str]
    frequency: torch.Tensor
    types: list[str]
    orthography: torch.Tensor
    phonology: torch.Tensor

    def __len__(self) -> int:
        return len(self.words)

    def __repr__(self) -> str:
        return f"WordSet({len(self)} items, e.g. {', '.join(self.words[:5])})"


@dataclass
class PMSP:
    """The PMSP (1996) materials, as returned by `load_pmsp`.

    Attributes:
        words: the 2,998 training words (Seidenberg & McClelland's corpus, as coded for PMSP simulation 3).
        taraban, glushko, besner, surface: test sets: Taraban & McClelland (1987) words; Glushko (1979) and Besner et al.
            (1990) nonwords; the words used for the surface dyslexia simulations.
        grapheme_labels: the grapheme each orthographic unit stands for (onset, vowel and coda units).
        phoneme_labels: the phoneme each phonological unit stands for.
    """

    words: WordSet
    taraban: WordSet
    glushko: WordSet
    besner: WordSet
    surface: WordSet
    grapheme_labels: list[str] = field(repr=False)
    phoneme_labels: list[str] = field(repr=False)

    def pronounce(self, phonology: torch.Tensor, threshold: float = 0.5) -> list[str]:
        """Turn phonological activations (items, 61) into pronunciation strings.

        The consonants of the units above `threshold` are read in unit order, which PMSP chose so that this is mostly
        the spoken order. As in PMSP, every pronunciation has exactly one vowel: the most active vowel unit, however
        weak. The exception to the order is a coda such as /ps/, /ks/ or /ts/: a marker unit ('P', 'K' or '+') says
        that the /p/, /k/ or /t/ comes before the /s/, so it is read at the marker's place, not at its own.
        """
        phonology = torch.as_tensor(phonology)
        if phonology.dim() == 1:
            phonology = phonology[None]
        markers = {"P": "p", "K": "k", "+": "t"}
        vowel_start = self.phoneme_labels.index("a")  # the first vowel unit
        coda_start = self.phoneme_labels.index("Y") + 1  # the unit after the last vowel unit
        result = []
        for row in phonology:
            phonemes, moved = [], set()
            on = row > threshold
            on[vowel_start:coda_start] = False
            on[vowel_start + row[vowel_start:coda_start].argmax()] = True
            for i in torch.nonzero(on).flatten().tolist():
                label = self.phoneme_labels[i]
                if label in markers:
                    phonemes.append(markers[label])
                    moved.add(markers[label])
                elif i >= coda_start and label in moved:
                    moved.discard(label)
                else:
                    phonemes.append(label)
            result.append("".join(phonemes))
        return result


def load_pmsp(root: Optional[str | os.PathLike] = None, download: bool = True) -> PMSP:
    """Load the PMSP (1996) training words and test sets, downloading them from David Plaut's website if needed.

    Args:
        root: folder to keep the downloaded archive in. Default: the CONNECT_DATA environment variable, or
            ~/.cache/connect.
        download: whether to download the archive if it is not already in `root`.
    """
    root = Path(root or os.environ.get("CONNECT_DATA") or Path.home() / ".cache" / "connect")
    archive = root / "pmsp" / Path(PMSP_URL).name
    if not archive.exists():
        if not download:
            raise FileNotFoundError(f"{archive} not found; call load_pmsp(download=True) to fetch it from {PMSP_URL}")
        archive.parent.mkdir(parents=True, exist_ok=True)
        tmp = archive.with_suffix(".part")
        urllib.request.urlretrieve(PMSP_URL, tmp)
        tmp.replace(archive)

    texts = {}
    with tarfile.open(archive, "r:gz") as tar:
        for name, stem in _PMSP_FILES.items():
            member = tar.extractfile(f"nets/share/{stem}.ex.Z")
            texts[name] = _uncompress(member.read()).decode("latin-1")

    grapheme_labels = ["?"] * N_GRAPHEMES
    phoneme_labels = ["?"] * N_PHONEMES
    sets = {name: _parse_examples(text, grapheme_labels, phoneme_labels) for name, text in texts.items()}
    return PMSP(**sets, grapheme_labels=grapheme_labels, phoneme_labels=phoneme_labels)


def _parse_examples(text: str, grapheme_labels: list[str], phoneme_labels: list[str]) -> WordSet:
    """Parse a Xerion example file as written by PMSP's writeSMexamples.

    Each item is a header line '# index word pronunciation frequency type', then the orthographic units, a ',', the
    phonological units and a ';'. A line's comment names the grapheme or phoneme of the unit that is on in that line.
    """
    words, prons, freqs, types, orth, phon = [], [], [], [], [], []
    for block in text.split(";"):
        lines = block.strip().splitlines()
        headers = [i for i, line in enumerate(lines) if line.startswith("# ") and len(line.split()) == 6 and line.split()[1].isdigit()]
        if not headers:
            continue
        _, _, word, pron, freq, kind = lines[headers[0]].split()
        o, p = "\n".join(lines[headers[0] + 1:]).split(",")
        words.append(word)
        prons.append(pron)
        freqs.append(float(freq))
        types.append(kind)
        orth.append(_units(o, N_GRAPHEMES, grapheme_labels, word))
        phon.append(_units(p, N_PHONEMES, phoneme_labels, word))
    return WordSet(words, prons, torch.tensor(freqs), types, torch.tensor(orth), torch.tensor(phon))


def _units(part: str, n: int, labels: list[str], word: str) -> list[float]:
    values = []
    for line in part.splitlines():
        numbers, _, comment = line.partition("#")
        numbers = [float(x) for x in numbers.split()]
        if comment.strip() and 1.0 in numbers:
            labels[len(values) + numbers.index(1.0)] = comment.strip()
        values += numbers
    if len(values) != n:
        raise ValueError(f"expected {n} units for {word!r}, found {len(values)}")
    return values


def _uncompress(data: bytes) -> bytes:
    """Decompress a Unix `compress` (.Z, LZW) file. Python's standard library has no decoder for this old format."""
    if data[:2] != b"\x1f\x9d":
        raise ValueError("not a .Z file")
    max_bits = data[2] & 0x1F
    block_mode = bool(data[2] & 0x80)
    out = io.BytesIO()
    table = [bytes([i]) for i in range(256)]
    if block_mode:
        table.append(b"")  # code 256 means "clear the table"
    bits, pos, bitbuf, nbits = 9, 3, 0, 0
    previous = None
    group_start = 3  # codes are read in groups of 8 at the same width; a width change skips to the end of the group
    while True:
        while nbits < bits:
            if pos >= len(data):
                return out.getvalue()
            bitbuf |= data[pos] << nbits
            pos += 1
            nbits += 8
        code = bitbuf & ((1 << bits) - 1)
        bitbuf >>= bits
        nbits -= bits
        if block_mode and code == 256:
            table = table[:257]
            previous = None
            pos = group_start + ((pos - group_start + bits - 1) // bits) * bits  # skip the rest of this group
            bitbuf, nbits, bits, group_start = 0, 0, 9, pos
            continue
        if code < len(table):
            entry = table[code]
            if previous is not None:
                table.append(previous + entry[:1])
        elif code == len(table) and previous is not None:
            entry = previous + previous[:1]
            table.append(entry)
        else:
            raise ValueError("corrupt .Z data")
        out.write(entry)
        previous = entry
        if len(table) >= (1 << bits) and bits < max_bits:
            pos = group_start + ((pos - group_start + bits - 1) // bits) * bits
            bitbuf, nbits = 0, 0
            bits += 1
            group_start = pos
