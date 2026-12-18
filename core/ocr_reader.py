"""EasyOCR license plate reader with 3-variant preprocessing & 25-read char voting."""

from __future__ import annotations

import logging
import re
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import easyocr
import numpy as np

logger = logging.getLogger(__name__)

_PLATE_CLEAN_RE = re.compile(r"[^A-Z0-9]")

# Plate states required by UI/API
STATE_LOOKING = "looking"
STATE_UNCERTAIN = "uncertain"
STATE_TOO_BLURRY = "found but too blurry to read"
STATE_READ = "read"


def vote_plate_reads(reads: Sequence[Tuple[str, float]]) -> Tuple[str, float]:
    """Combine up to 25 (text, confidence) reads via char-by-char confidence vote.

    Returns (winning_plate_text, average_confidence).
    """
    valid = [(t.strip().upper(), float(c)) for t, c in reads if t and float(c) > 0.0]
    if not valid:
        return "", 0.0

    # 1. Confidence-weighted vote for plate string length
    len_weights: Dict[int, float] = defaultdict(float)
    for text, conf in valid:
        len_weights[len(text)] += conf
    target_len = max(len_weights.items(), key=lambda kv: kv[1])[0]

    # 2. Character-by-character confidence-weighted vote across matching-length reads
    matching = [(t, c) for t, c in valid if len(t) == target_len]
    if not matching:
        matching = valid
        target_len = len(matching[0][0])

    chars: List[str] = []
    pos_scores: List[float] = []
    for pos in range(target_len):
        char_weights: Dict[str, float] = defaultdict(float)
        total_w = 0.0
        for text, conf in matching:
            if pos < len(text):
                ch = text[pos]
                char_weights[ch] += conf
                total_w += conf
        best_ch, best_w = max(char_weights.items(), key=lambda kv: kv[1])
        chars.append(best_ch)
        pos_scores.append(best_w / max(1e-6, total_w))

    # Confidence combines mean input confidence of matching reads and positional agreement
    mean_conf = sum(c for _, c in matching) / len(matching)
    agreement = sum(pos_scores) / len(pos_scores)
    combined_conf = min(1.0, mean_conf * (0.5 + 0.5 * agreement))
    return "".join(chars), round(combined_conf, 3)


@dataclass
class TrackOCRState:
    best_sharpness: float = 0.0
    best_text: str = ""
    best_conf: float = 0.0
    plate_state: str = STATE_LOOKING
    reads: Deque[Tuple[str, float]] = field(default_factory=lambda: deque(maxlen=25))
    attempts: int = 0


class PlateOCRReader:
    """Extracts and stabilizes license plate text per tracked vehicle."""

    def __init__(
        self,
        languages: List[str],
        use_gpu: bool = False,
        model_storage_directory: Optional[str] = None,
    ) -> None:
        logger.info("Initializing EasyOCR (languages=%s, gpu=%s)", languages, use_gpu)
        self.reader = easyocr.Reader(
            languages,
            gpu=use_gpu,
            model_storage_directory=model_storage_directory,
            verbose=False,
        )
        self._tracks: Dict[int, TrackOCRState] = {}

    @staticmethod
    def compute_sharpness(crop: np.ndarray) -> float:
        if crop.size == 0:
            return 0.0
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    @staticmethod
    def preprocess_variants(crop: np.ndarray) -> List[np.ndarray]:
        """Enlarge small plates to ~80 px tall, apply unsharp mask + CLAHE,
        and return 3 versions: gray, Otsu threshold, and inverted."""
        h, w = crop.shape[:2]
        if h < 80:
            scale = 80.0 / max(1, h)
            crop = cv2.resize(
                crop,
                (max(1, int(round(w * scale))), 80),
                interpolation=cv2.INTER_CUBIC,
            )

        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop

        # Unsharp mask
        blurred = cv2.GaussianBlur(gray, (0, 0), sigmaX=1.5)
        sharpened = cv2.addWeighted(gray, 1.5, blurred, -0.5, 0)

        # CLAHE contrast normalization
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        enhanced = clahe.apply(sharpened)

        # Otsu threshold and inverted threshold
        _, otsu = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        inverted = cv2.bitwise_not(otsu)

        return [enhanced, otsu, inverted]

    @staticmethod
    def clean_text(raw: str) -> str:
        return _PLATE_CLEAN_RE.sub("", raw.upper().strip())

    def _ocr_single_image(self, img: np.ndarray) -> Tuple[str, float]:
        results = self.reader.readtext(
            img,
            allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
            detail=1,
            paragraph=False,
        )
        if not results:
            return "", 0.0

        sorted_res = sorted(results, key=lambda r: r[0][0][0])
        parts: List[str] = []
        confs: List[float] = []
        for _, txt, conf in sorted_res:
            cleaned = self.clean_text(txt)
            if cleaned:
                parts.append(cleaned)
                confs.append(float(conf))

        candidate = "".join(parts)
        avg_conf = sum(confs) / len(confs) if confs else 0.0
        return candidate, avg_conf

    def read_plate(
        self, track_id: int, plate_crop: np.ndarray
    ) -> Tuple[str, float, str, bool]:
        """Run 3-variant OCR on a plate crop and vote over the last 25 reads.

        Returns (display_text, confidence, plate_state, is_sharper_crop).
        """
        state = self._tracks.setdefault(track_id, TrackOCRState())
        if plate_crop is None or plate_crop.size == 0:
            return state.best_text, state.best_conf, state.plate_state, False

        sharpness = self.compute_sharpness(plate_crop)
        is_sharper = sharpness > state.best_sharpness
        if is_sharper:
            state.best_sharpness = sharpness

        # Skip redundant OCR once we have a high-confidence consensus unless crop is sharper
        if (
            state.plate_state == STATE_READ
            and state.best_conf >= 0.80
            and len(state.reads) >= 5
            and not is_sharper
        ):
            return state.best_text, state.best_conf, state.plate_state, False

        state.attempts += 1
        variants = self.preprocess_variants(plate_crop)

        best_variant_text = ""
        best_variant_conf = 0.0
        for variant in variants:
            txt, conf = self._ocr_single_image(variant)
            # Prefer longer valid reads weighted by confidence
            score = conf * min(1.0, len(txt) / 5.0)
            best_score = best_variant_conf * min(1.0, len(best_variant_text) / 5.0)
            if txt and score > best_score:
                best_variant_text = txt
                best_variant_conf = conf

        if len(best_variant_text) >= 2 and best_variant_conf > 0.0:
            state.reads.append((best_variant_text, best_variant_conf))
            voted_text, voted_conf = vote_plate_reads(list(state.reads))
            state.best_conf = voted_conf

            if (len(voted_text) >= 4 and voted_conf >= 0.40) or (
                len(voted_text) >= 5 and voted_conf >= 0.30
            ):
                state.best_text = voted_text
                state.plate_state = STATE_READ
            else:
                state.best_text = "?"
                state.plate_state = STATE_UNCERTAIN
        else:
            if state.plate_state == STATE_LOOKING:
                if state.best_sharpness < 35.0 or plate_crop.shape[0] < 14:
                    state.plate_state = STATE_TOO_BLURRY
                    state.best_text = ""
                else:
                    state.plate_state = STATE_UNCERTAIN
                    state.best_text = "?"

        return state.best_text, state.best_conf, state.plate_state, is_sharper

    def drop_track(self, track_id: int) -> None:
        self._tracks.pop(track_id, None)

    def reset(self) -> None:
        self._tracks.clear()
