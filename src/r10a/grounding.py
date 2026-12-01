"""Pixel-only visual memory matching with an explicit Windows OCR fallback.

No DOM, accessibility tree, application internals or model-generated coordinates.
Ambiguous targets return no point so the caller can ask instead of misclicking.
"""
from __future__ import annotations

import asyncio
import io
import hashlib
from collections import OrderedDict
import math
import threading
import unicodedata
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any, Callable


@dataclass(frozen=True)
class VisualMatch:
    bbox: tuple[int, int, int, int]  # left, top, right, bottom
    confidence: float
    method: str
    text: str = ""

    @property
    def point(self) -> tuple[int, int]:
        x0, y0, x1, y1 = self.bbox
        return (x0 + x1) // 2, (y0 + y1) // 2


@dataclass(frozen=True)
class GroundingResult:
    point: tuple[int, int] | None
    bbox: tuple[int, int, int, int] | None
    confidence: float
    method: str
    alternatives: tuple[VisualMatch, ...] = ()
    reason: str = ""

    @property
    def ok(self) -> bool:
        return self.point is not None


def _normalize(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def _overlap(first, second) -> float:
    x0, y0 = max(first[0], second[0]), max(first[1], second[1])
    x1, y1 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0, x1 - x0) * max(0, y1 - y0)
    smaller = min((first[2]-first[0])*(first[3]-first[1]), (second[2]-second[0])*(second[3]-second[1]))
    return intersection / max(1, smaller)


class WindowsOCR:
    """WinRT OCR on one persistent event loop; Japanese collections use indexing."""
    def __init__(self, language: str = "ja") -> None:
        self.language = language
        self._loop = None
        self._thread = None
        self._engine = None
        self._lock = threading.Lock()
        self._cache = OrderedDict()

    async def _read(self, image) -> list[VisualMatch]:
        from winsdk.windows.globalization import Language
        from winsdk.windows.graphics.imaging import BitmapDecoder
        from winsdk.windows.media.ocr import OcrEngine
        from winsdk.windows.storage.streams import DataWriter, InMemoryRandomAccessStream
        if self._engine is None:
            self._engine = OcrEngine.try_create_from_language(Language(self.language))
            if self._engine is None:
                raise RuntimeError(f"Windows OCR language unavailable: {self.language}")
        buffer = io.BytesIO()
        image.convert("RGB").save(buffer, "PNG")
        stream = InMemoryRandomAccessStream()
        writer = DataWriter(stream.get_output_stream_at(0))
        writer.write_bytes(buffer.getvalue())
        await writer.store_async()
        stream.seek(0)
        decoder = await BitmapDecoder.create_async(stream)
        bitmap = await decoder.get_software_bitmap_async()
        found = await self._engine.recognize_async(bitmap)
        matches = []
        for index in range(found.lines.size):
            line = found.lines.get_at(index)
            words = []
            for word_index in range(line.words.size):
                word = line.words.get_at(word_index)
                rect = word.bounding_rect
                box = (round(rect.x), round(rect.y), round(rect.x + rect.width), round(rect.y + rect.height))
                words.append(VisualMatch(box, 1.0, "windows_ocr", word.text))
            matches.extend(words)
            # WinRT Japanese text often has one word per character. Join only
            # neighbouring words, not unrelated controls on the same screen row.
            runs: list[list[VisualMatch]] = []
            for word in words:
                if not runs or word.bbox[0] - runs[-1][-1].bbox[2] > max(14, (word.bbox[3]-word.bbox[1])*0.9):
                    runs.append([word])
                else:
                    runs[-1].append(word)
            for run in runs:
                if len(run) > 1:
                    box = (min(w.bbox[0] for w in run), min(w.bbox[1] for w in run),
                           max(w.bbox[2] for w in run), max(w.bbox[3] for w in run))
                    matches.append(VisualMatch(box, 1.0, "windows_ocr", "".join(w.text for w in run)))
        return matches

    def read(self, image) -> list[VisualMatch]:
        # Cache pixels, never paths or window identities. A changed field or
        # one-pixel status change must obtain its own OCR result.
        frame=image.convert('RGB')
        key=(self.language,frame.size,hashlib.sha256(frame.tobytes()).digest())
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return list(self._cache[key])
            if self._loop is None:
                self._loop = asyncio.new_event_loop()
                self._thread = threading.Thread(target=self._loop.run_forever, daemon=True, name="r10a-ocr")
                self._thread.start()
            result=asyncio.run_coroutine_threadsafe(self._read(frame), self._loop).result(timeout=15)
            self._cache[key]=tuple(result)
            if len(self._cache)>64:self._cache.popitem(last=False)
            return list(result)


class Grounder:
    def __init__(self, *, threshold: float = 0.83, ambiguity_margin: float = 0.035,
                 scales: tuple[float, ...] = (1.0, 0.75, 0.9, 1.1, 1.25, 1.5),
                 ocr: Any | None = None) -> None:
        if not 0 < threshold <= 1 or not scales or any(scale <= 0 for scale in scales):
            raise ValueError("Invalid grounding threshold or scales")
        self.threshold, self.ambiguity_margin, self.scales = threshold, ambiguity_margin, scales
        self.ocr = ocr

    def candidates(self, image, template) -> tuple[VisualMatch, ...]:
        """Pixel proposals only; callers must explicitly resolve ambiguity."""
        return tuple(self._templates(image,template))

    def locate(self, image, template=None, text: str = "", expected: tuple[int, int] | None = None, ignore_rects=None) -> GroundingResult:
        matches = self._templates(image, template, ignore_rects) if template is not None else []
        result = self._choose(matches, expected)
        if result.ok:
            return result
        if text:
            try:
                if self.ocr is None:
                    self.ocr = WindowsOCR()
                reader = self.ocr.read if hasattr(self.ocr, "read") else self.ocr
                wanted = _normalize(text)
                text_matches = []
                for match in reader(image):
                    actual = _normalize(match.text)
                    score = 1.0 if actual == wanted else SequenceMatcher(None, wanted, actual).ratio()
                    if wanted and score >= 0.84:
                        text_matches.append(VisualMatch(match.bbox, score, "ocr", match.text))
                ocr_result = self._choose(self._deduplicate(text_matches), expected)
                if ocr_result.ok or not matches:
                    return ocr_result
            except Exception as exc:
                return GroundingResult(None, None, result.confidence, result.method, result.alternatives,
                                       f"{result.reason}; OCR unavailable: {exc}")
        return result

    def _templates(self, image, template, ignore_rects=None) -> list[VisualMatch]:
        import cv2
        import numpy as np
        from PIL import Image
        field = np.asarray(image.convert("RGB"), dtype=np.uint8)
        part = np.asarray(template.convert("RGB"), dtype=np.uint8)
        mask=None
        if ignore_rects:
            from .visual_mask import pixel_mask
            mask=pixel_mask(template.size,ignore_rects)
        if part.shape[0] < 3 or part.shape[1] < 3:
            return []
        # Per-channel spatial variance, so solid red isn't mistaken for detail.
        if float(part.astype(float).std(axis=(0, 1)).max()) < 3.0:
            return []
        # A patch containing only horizontal rules can slide arbitrarily in x,
        # yielding many equally perfect positions; vertical stripes have the
        # corresponding y ambiguity. Require visible signal in both axes before
        # correlation can identify a point. The caller may expand the crop or OCR.
        signed = part.astype(np.float32)
        gradient_x = float(np.abs(np.diff(signed, axis=1)).mean())
        gradient_y = float(np.abs(np.diff(signed, axis=0)).mean())
        if min(gradient_x, gradient_y) < 0.1:
            return []
        matches = []
        for scale in self.scales:
            width, height = round(template.width * scale), round(template.height * scale)
            if min(width, height) < 3 or width > image.width or height > image.height:
                continue
            needle = part if scale == 1 else np.asarray(template.resize((width, height), Image.Resampling.LANCZOS))
            if mask is not None:
                scaled_mask=mask if scale==1 else cv2.resize(mask,(width,height),interpolation=cv2.INTER_NEAREST)
                surface=1.-cv2.matchTemplate(field,needle,cv2.TM_SQDIFF_NORMED,mask=scaled_mask)
            else:surface = cv2.matchTemplate(field, needle, cv2.TM_CCOEFF_NORMED)
            surface = np.nan_to_num(surface, nan=-1, posinf=-1, neginf=-1)
            for _ in range(5):
                _, score, _, (x, y) = cv2.minMaxLoc(surface)
                if score < self.threshold:
                    break
                # Correlation alone ignores uniform colour shifts. Confirm the
                # actual appearance so different colour-state buttons do not pass.
                patch = field[y:y+height, x:x+width]
                colour_error = float(np.abs(patch.astype(float) - needle.astype(float)).mean()) / 255
                confidence = min(float(score), max(0, 1 - colour_error * 2))
                if confidence >= self.threshold:
                    matches.append(VisualMatch((x, y, x + width, y + height), confidence, "template"))
                surface[max(0,y-height+1):min(surface.shape[0],y+height),
                        max(0,x-width+1):min(surface.shape[1],x+width)] = -1
        return self._deduplicate(matches)

    @staticmethod
    def _deduplicate(matches: list[VisualMatch]) -> list[VisualMatch]:
        kept = []
        for match in sorted(matches, key=lambda item: item.confidence, reverse=True):
            if not any(_overlap(match.bbox, other.bbox) > 0.55 for other in kept):
                kept.append(match)
        return kept

    def _choose(self, matches: list[VisualMatch], expected) -> GroundingResult:
        if not matches:
            return GroundingResult(None, None, 0.0, "none", reason="No sufficiently strong visual target")
        best = matches[0]
        close = [m for m in matches if best.confidence - m.confidence <= self.ambiguity_margin]
        if len(close) > 1:
            # An old point is a tie breaker only when a candidate still occupies
            # it; nearest-neighbour guessing after a layout change is unsafe.
            anchored = [] if expected is None else [m for m in close if
                m.bbox[0] <= expected[0] < m.bbox[2] and m.bbox[1] <= expected[1] < m.bbox[3]]
            if len(anchored) != 1:
                return GroundingResult(None, None, best.confidence, best.method, tuple(matches[:10]),
                                       "Multiple visually equivalent targets; ask the user")
            best = anchored[0]
        return GroundingResult(best.point, best.bbox, best.confidence, best.method, tuple(matches[:10]))
