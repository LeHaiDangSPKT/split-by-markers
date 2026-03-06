import argparse
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, List, Optional, Tuple


def _norm(s: str) -> str:
    """
    Normalize ASR text for robust marker matching:
    - lowercase
    - replace punctuation with spaces
    - collapse whitespace
    """
    s = s.lower()
    s = re.sub(r"[^a-z0-9]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _default_marker_regex(kind: str) -> re.Pattern:
    """
    Match common Whisper variants for the default markers:
      "ONE TWO THREE START/END"  and  "1 2 3 START/END"
    We run this on normalized text (lowercase, punctuation removed).
    """
    if kind not in {"start", "end"}:
        raise ValueError("kind must be 'start' or 'end'")
    tail = "start" if kind == "start" else "end"
    # word boundaries are a bit loose because text is normalized
    return re.compile(rf"(?<!\w)(one|1)\s+(two|2)\s+(three|3)\s+{tail}(?!\w)")


def _find_marker_time(segment: dict, marker_norm: str, which: str) -> Optional[float]:
    """
    Return an approximate timestamp (seconds) for the marker within a segment.
    Prefers word-level timestamps if present; otherwise falls back to segment boundaries.
    which: "start" => earliest time (marker start), "end" => latest time (marker end)
    """
    text_norm = _norm(segment.get("text", ""))
    if marker_norm not in text_norm:
        return None

    words = segment.get("words")
    if isinstance(words, list) and words:
        if which == "start":
            for w in words:
                wtxt = _norm(str(w.get("word", "")))
                # marker may span multiple words; we just anchor to first word in this segment.
                if wtxt:
                    return float(w.get("start", segment.get("start", 0.0)))
            return float(segment.get("start", 0.0))
        else:
            for w in reversed(words):
                wtxt = _norm(str(w.get("word", "")))
                if wtxt:
                    return float(w.get("end", segment.get("end", 0.0)))
            return float(segment.get("end", 0.0))

    # Fallback: use segment start/end
    return float(segment.get("start" if which == "start" else "end", 0.0))


def _is_one_two_three_token(tok: str, which: str) -> bool:
    tok = _norm(tok)
    if which == "one":
        return tok in {"one", "1"}
    if which == "two":
        return tok in {"two", "2", "to"}  # "two" is sometimes transcribed as "to"
    if which == "three":
        return tok in {"three", "3"}
    raise ValueError("which must be one/two/three")


def _find_marker_bounds_in_words(words: List[dict], kind: str) -> Optional[Tuple[float, float]]:
    """
    Find the marker phrase bounds using word timestamps.
    Returns (marker_start_time, marker_end_time) or None.

    kind: "start" or "end"
    Matches: one/1 two/2 (and sometimes "to") three/3 start|end
    """
    if kind not in {"start", "end"}:
        raise ValueError("kind must be 'start' or 'end'")
    tail = "start" if kind == "start" else "end"

    # Build a normalized token list with their times
    toks: List[Tuple[str, float, float]] = []
    for w in words:
        wt = str(w.get("word", "")).strip()
        if not wt:
            continue
        s = float(w.get("start", 0.0))
        e = float(w.get("end", s))
        toks.append((_norm(wt), s, e))

    for i in range(0, max(0, len(toks) - 3)):
        t1, s1, e1 = toks[i]
        t2, s2, e2 = toks[i + 1]
        t3, s3, e3 = toks[i + 2]
        t4, s4, e4 = toks[i + 3]

        if _is_one_two_three_token(t1, "one") and _is_one_two_three_token(t2, "two") and _is_one_two_three_token(t3, "three") and t4 == tail:
            return (s1, e4)

    return None


def _find_default_marker_time(segment: dict, which: str) -> Optional[float]:
    """
    Like _find_marker_time, but uses regex for the default markers to handle
    one/1 two/2 three/3 variants.
    """
    text_norm = _norm(segment.get("text", ""))
    rx = _default_marker_regex(which)
    if not rx.search(text_norm):
        return None
    # Anchor like _find_marker_time (best-effort time inside the segment)
    return _find_marker_time(segment, marker_norm=text_norm, which=which)


@dataclass
class Cut:
    start: float
    end: float


def _extract_cuts(
    segments: Iterable[dict],
    start_marker: str,
    end_marker: str,
    min_duration: float = 0.2,
    trim_markers: bool = True,
    trim_pad: float = 0.05,
) -> List[Cut]:
    start_norm = _norm(start_marker)
    end_norm = _norm(end_marker)
    use_default_start = start_norm == _norm("ONE TWO THREE START")
    use_default_end = end_norm == _norm("ONE TWO THREE END")

    starts: List[float] = []
    ends: List[float] = []

    for seg in segments:
        words = seg.get("words")

        # Prefer accurate word bounds to trim marker audio out of the clip
        if trim_markers and isinstance(words, list) and words:
            sb = _find_marker_bounds_in_words(words, kind="start") if use_default_start else None
            eb = _find_marker_bounds_in_words(words, kind="end") if use_default_end else None
            if sb is not None:
                # clip should start AFTER marker ends
                starts.append(float(sb[1]) + trim_pad)
            if eb is not None:
                # clip should end BEFORE marker starts
                ends.append(max(0.0, float(eb[0]) - trim_pad))
            # If word-bounds found for either marker, continue; otherwise fall back below.
            if sb is not None or eb is not None:
                continue

        # Fallback (segment-level): will still include some marker audio; we apply pad to reduce it.
        st0 = (
            _find_default_marker_time(seg, which="start")
            if use_default_start
            else _find_marker_time(seg, start_norm, which="start")
        )
        if st0 is not None:
            starts.append(float(seg.get("end", st0)) + trim_pad if trim_markers else st0)

        et0 = (
            _find_default_marker_time(seg, which="end")
            if use_default_end
            else _find_marker_time(seg, end_norm, which="end")
        )
        if et0 is not None:
            ends.append(max(0.0, float(seg.get("start", et0)) - trim_pad) if trim_markers else et0)

    cuts: List[Cut] = []
    si = 0
    ei = 0

    # Pair sequentially: each START pairs with the next END after it.
    while si < len(starts) and ei < len(ends):
        s = starts[si]
        # advance end pointer until it is after start
        while ei < len(ends) and ends[ei] <= s:
            ei += 1
        if ei >= len(ends):
            break
        e = ends[ei]
        si += 1
        ei += 1

        if e - s >= min_duration:
            cuts.append(Cut(start=s, end=e))

    return cuts


def _run_ffmpeg_cut(
    ffmpeg: str,
    input_path: Path,
    output_path: Path,
    start: float,
    end: float,
    reencode: bool,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    duration = max(0.0, end - start)

    # -ss before -i is faster (seeks) but less accurate; here we keep it before -i for speed.
    # If you need frame-accurate cuts, use --reencode.
    cmd: List[str] = [
        ffmpeg,
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start:.3f}",
        "-i",
        str(input_path),
        "-t",
        f"{duration:.3f}",
    ]

    if reencode:
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-c:a", "aac"]
    else:
        cmd += ["-c", "copy"]

    cmd += [str(output_path)]
    subprocess.run(cmd, check=True)


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Split a video into multiple clips using spoken markers (offline, free)."
    )
    ap.add_argument("input", help="Input video file path, e.g. input.mp4")
    ap.add_argument(
        "--out",
        default="outputs",
        help="Output directory (default: outputs)",
    )
    ap.add_argument(
        "--model",
        default="base",
        help="Whisper model size: tiny/base/small/medium/large (default: base)",
    )
    ap.add_argument(
        "--language",
        default=None,
        help="Optional language code, e.g. en, vi (default: auto)",
    )
    ap.add_argument(
        "--start-marker",
        default="ONE TWO THREE START",
        help='Start marker phrase (default: "ONE TWO THREE START")',
    )
    ap.add_argument(
        "--end-marker",
        default="ONE TWO THREE END",
        help='End marker phrase (default: "ONE TWO THREE END")',
    )
    ap.add_argument(
        "--reencode",
        action="store_true",
        help="Re-encode for more accurate cuts (slower). Default is stream copy.",
    )
    ap.add_argument(
        "--min-duration",
        type=float,
        default=0.2,
        help="Minimum clip duration in seconds (default: 0.2)",
    )
    ap.add_argument(
        "--dump-transcript",
        action="store_true",
        help="Write transcript with timestamps to <out>/transcript.txt for debugging.",
    )
    ap.add_argument(
        "--keep-markers",
        action="store_true",
        help="If set, clips will include the marker audio. Default behavior trims markers out.",
    )
    ap.add_argument(
        "--trim-pad",
        type=float,
        default=0.05,
        help="Seconds to pad when trimming marker edges (default: 0.05).",
    )
    args = ap.parse_args()

    input_path = Path(args.input).expanduser().resolve()
    out_dir = Path(args.out).expanduser().resolve()

    if not input_path.exists():
        raise SystemExit(f"Input not found: {input_path}")

    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise SystemExit(
            "ffmpeg.exe not found in PATH. Install FFmpeg, then reopen PowerShell.\n"
            'Tip: winget install --id Gyan.FFmpeg.Essentials --silent'
        )

    import whisper  # type: ignore

    model = whisper.load_model(args.model)
    transcribe_kwargs: dict[str, Any] = {
        "fp16": False,
        "verbose": False,
        # Best-effort: word timestamps help locate markers more accurately.
        "word_timestamps": True,
    }
    if args.language:
        transcribe_kwargs["language"] = args.language

    result = model.transcribe(str(input_path), **transcribe_kwargs)
    segments = result.get("segments") or []

    if args.dump_transcript:
        out_dir.mkdir(parents=True, exist_ok=True)
        transcript_path = out_dir / "transcript.txt"
        with transcript_path.open("w", encoding="utf-8") as f:
            for seg in segments:
                s = float(seg.get("start", 0.0))
                e = float(seg.get("end", 0.0))
                t = str(seg.get("text", "")).strip()
                f.write(f"[{s:8.2f} -> {e:8.2f}] {t}\n")
        print(f"Wrote transcript: {transcript_path}")

    cuts = _extract_cuts(
        segments=segments,
        start_marker=args.start_marker,
        end_marker=args.end_marker,
        min_duration=args.min_duration,
        trim_markers=not args.keep_markers,
        trim_pad=float(args.trim_pad),
    )

    print(f"Found {len(cuts)} clip(s).")
    if not cuts:
        print("No START/END pairs detected. Try:")
        print('- Speak clearer: "one two three start" / "one two three end"')
        print("- Use --language en (or your language)")
        print("- Use a bigger model: --model small")
        return 2

    for i, c in enumerate(cuts, start=1):
        out_path = out_dir / f"clip_{i:03d}.mp4"
        print(f"[{i:03d}] {c.start:.2f}s -> {c.end:.2f}s  =>  {out_path.name}")
        _run_ffmpeg_cut(
            ffmpeg=ffmpeg,
            input_path=input_path,
            output_path=out_path,
            start=c.start,
            end=c.end,
            reencode=bool(args.reencode),
        )

    print(f"Done. Output folder: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


