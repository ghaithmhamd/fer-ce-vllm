"""Action Units (FACS): names, facial regions and textual cues.

The regions are normalised boxes (x0, y0, x1, y1) in [0, 1] on an *aligned* face
crop (eyes roughly horizontal, as in the RAF aligned images). They are used:
  * to build the AU prior mask of the Causal Emotion Grounding (CEG) loss,
  * to map facial cues mentioned in a generated explanation to image regions,
  * to compute region-level occlusion importance for the faithfulness score.
"""
from __future__ import annotations

import re
import numpy as np

# FACS names of the AUs most often annotated in in-the-wild datasets.
AU_NAMES = {
    1: "inner brow raiser", 2: "outer brow raiser", 4: "brow lowerer",
    5: "upper lid raiser", 6: "cheek raiser", 7: "lid tightener",
    9: "nose wrinkler", 10: "upper lip raiser", 12: "lip corner puller",
    14: "dimpler", 15: "lip corner depressor", 16: "lower lip depressor",
    17: "chin raiser", 20: "lip stretcher", 23: "lip tightener",
    24: "lip pressor", 25: "lips part", 26: "jaw drop", 27: "mouth stretch",
    43: "eyes closed", 45: "blink",
}

# Short natural-language cue for each AU (used to build explanation targets).
AU_CUES = {
    1: "raised inner eyebrows", 2: "raised outer eyebrows", 4: "lowered, knitted eyebrows",
    5: "widened eyes", 6: "raised cheeks", 7: "tightened eyelids",
    9: "wrinkled nose", 10: "raised upper lip", 12: "pulled-up lip corners (smile)",
    14: "dimpled mouth corners", 15: "lowered lip corners", 16: "lowered lower lip",
    17: "raised chin", 20: "stretched lips", 23: "tightened lips", 24: "pressed lips",
    25: "parted lips", 26: "dropped jaw", 27: "wide-open mouth",
    43: "closed eyes", 45: "blinking eyes",
}

REGIONS = {
    "brows": [(0.08, 0.12, 0.92, 0.38)],
    "eyes": [(0.08, 0.28, 0.92, 0.52)],
    "nose": [(0.32, 0.38, 0.68, 0.66)],
    "cheeks": [(0.02, 0.45, 0.34, 0.72), (0.66, 0.45, 0.98, 0.72)],
    "mouth": [(0.18, 0.60, 0.82, 0.92)],
    "chin": [(0.25, 0.82, 0.75, 1.00)],
}
REGION_NAMES = list(REGIONS)

AU_TO_REGION = {
    1: "brows", 2: "brows", 4: "brows",
    5: "eyes", 7: "eyes", 43: "eyes", 45: "eyes",
    6: "cheeks", 9: "nose",
    10: "mouth", 12: "mouth", 14: "mouth", 15: "mouth", 16: "mouth", 20: "mouth",
    23: "mouth", 24: "mouth", 25: "mouth", 26: "mouth", 27: "mouth",
    17: "chin",
}
AU_LIST = sorted(AU_TO_REGION)  # fixed order for the multi-label AU head

# words in a generated sentence -> region (for cue extraction)
REGION_KEYWORDS = {
    "brows": ["brow", "eyebrow", "forehead", "frown"],
    "eyes": ["eye", "lid", "gaze", "stare", "squint"],
    "nose": ["nose", "nostril"],
    "cheeks": ["cheek"],
    "mouth": ["mouth", "lip", "smil", "teeth", "grin", "jaw"],
    "chin": ["chin"],
}


def parse_aus(s) -> list[int]:
    """'1+2+12+25' / '1,2,12' / 'AU1 AU12' / [1, 2] -> [1, 2, 12, 25]"""
    if s is None or (isinstance(s, float) and np.isnan(s)):
        return []
    if isinstance(s, (list, tuple)):
        return sorted({int(a) for a in s})
    nums = re.findall(r"\d+", str(s))
    return sorted({int(n) for n in nums})


def au_multihot(aus: list[int]) -> np.ndarray:
    v = np.zeros(len(AU_LIST), dtype=np.float32)
    for a in aus:
        if a in AU_TO_REGION:
            v[AU_LIST.index(a)] = 1.0
    return v


def region_mask(region: str, h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.float32)
    for x0, y0, x1, y1 in REGIONS[region]:
        r0, r1 = int(np.floor(y0 * h)), int(np.ceil(y1 * h))
        c0, c1 = int(np.floor(x0 * w)), int(np.ceil(x1 * w))
        m[r0:r1, c0:c1] = 1.0
    return m


def au_prior_mask(aus: list[int], h: int, w: int) -> np.ndarray:
    """Union of the regions of the active AUs. All-ones if no AU is known
    (the grounding term then becomes neutral for that sample)."""
    regs = {AU_TO_REGION[a] for a in aus if a in AU_TO_REGION}
    if not regs:
        return np.ones((h, w), dtype=np.float32)
    m = np.zeros((h, w), dtype=np.float32)
    for r in regs:
        m = np.maximum(m, region_mask(r, h, w))
    return m


def regions_of_aus(aus: list[int]) -> set[str]:
    return {AU_TO_REGION[a] for a in aus if a in AU_TO_REGION}


def regions_in_text(text: str) -> set[str]:
    t = text.lower()
    found = set()
    if any(k in t for k in REGION_KEYWORDS["brows"]):
        found.add("brows")
        t = re.sub(r"eye\s?brows?|brows?", " ", t)  # so that "eyebrow" does not count as "eye"
    for r, kws in REGION_KEYWORDS.items():
        if r != "brows" and any(k in t for k in kws):
            found.add(r)
    return found
