#!/usr/bin/env python3
"""Render docs/assets/benchmarks.svg from measured magneto phase results."""

from __future__ import annotations

import html
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT_SVG = ROOT / "docs" / "assets" / "benchmarks.svg"

W = 1280
H = 820

BG = "#0F172A"
CARD_BG = "#162032"
CARD_BORDER = "#263449"
TRACK_BG = "#0B1220"
TEXT_PRIMARY = "#F8FAFC"
TEXT_SECONDARY = "#94A3B8"
TEXT_MUTED = "#64748B"

PREFILL_4K = "#38BDF8"
PREFILL_16K = "#0284C7"
DECODE_C16 = "#2DD4BF"
DECODE_C1 = "#818CF8"

SANS = '-apple-system, BlinkMacSystemFont, "Segoe UI", system-ui, sans-serif'
MONO = 'ui-monospace, "SF Mono", Menlo, Consolas, monospace'

KPI_CARDS = [
    {
        "eyebrow": "QWEN4-35B-A3B · 2× TP=2 FP8",
        "value": "5,821",
        "unit": "tok/s",
        "detail": "1K prefill (0.18s TTFT) · 457.5 c=16 pure",
        "accent": PREFILL_4K,
    },
    {
        "eyebrow": "QWEN4-35B-A3B · FITQ 5.00bpw",
        "value": "5,500",
        "unit": "tok/s",
        "detail": "TP=2 1K · 90.8 1× DFlash2 k=3 · 20.8 GiB RSS",
        "accent": PREFILL_4K,
    },
    {
        "eyebrow": "INKLING-2-MINI · 2× EP=2 FITQ 2.89",
        "value": "8,137",
        "unit": "tok/s",
        "detail": "4K native (7,691 HTTP) · 820.1 c=16 · 265.7 GSM8K",
        "accent": DECODE_C16,
    },
    {
        "eyebrow": "INKLING-2-MINI · 2× DP=2 FITQ 2.89",
        "value": "498.6",
        "unit": "tok/s",
        "detail": "16-stream HTTP decode · 1.40s TTFT · 6,139 16K",
        "accent": DECODE_C16,
    },
]

PREFILL_GROUPS = [
    (
        "QWEN4-35B-A3B · MAGNETO-BENCH",
        [
            ("2× TP=2 FP8 (off)", 5294, 4678, "5,294 / 4,678", "1K 5,821 · 0.18s"),
            ("2× TP=2 FITQ 5.00 (off)", 5040, 4472, "5,040 / 4,472", "1K 5,500"),
            ("2× TP=2 FITQ 5.00 + DFlash2", 4912, 4372, "4,912 / 4,372", "1K 5,300 · 0.19s"),
            ("1× FITQ 5.00 (off)", 3876, 3328, "3,876 / 3,328", "1K 4,666"),
        ],
    ),
    (
        "INKLING-2-MINI · PHASE 1",
        [
            ("2× EP=2 FITQ 2.89 (native)", 8137, 7519, "8,137 / 7,519", "1K 7,089 · 0.14s"),
            ("2× EP=2 FITQ 2.89 (HTTP)", 7691, 7520, "7,691 / 7,520", "0.54s 4K TTFT"),
            ("1× turbo-v5 .dynamo (HTTP)", 6261, 6338, "6,261 / 6,338", "0.66s 4K TTFT"),
            ("2× DP=2 FITQ 2.89 (HTTP)", 6001, 6139, "6,001 / 6,139", "0.69s 4K TTFT"),
        ],
    ),
]

DECODE_GROUPS = [
    (
        "QWEN4-35B-A3B · PURE @ 1K",
        [
            ("2× TP=2 FP8", 457.5, 88.0, "457.5", "88.0 c=1 · 121.7 MTP @ 4K"),
            ("2× TP=2 FITQ 5.00", 371.1, 69.3, "371.1", "69.3 c=1 · 81.6 DFlash2 @ 128"),
            ("1× FITQ 5.00", 270.8, 63.8, "270.8", "63.8 c=1 · 90.8 DFlash2 k=3"),
        ],
    ),
    (
        "INKLING-2-MINI · PHASE 1",
        [
            ("2× EP=2 FITQ 2.89 (native)", 820.1, 199.5, "820.1", "199.5 c=1 df · 399.4 burst"),
            ("1× FITQ 2.89 (native)", 679.9, 184.2, "679.9", "184.2 c=1 df · 356.8 burst"),
            ("2× DP=2 FITQ 2.89 (HTTP)", 498.6, 169.2, "498.6", "169.2 c=1 · 1.40s TTFT"),
            ("2× EP=2 FITQ 2.89 (HTTP)", 400.6, 265.7, "400.6", "265.7 GSM8K 96%"),
            ("1× FITQ 2.89 (HTTP)", 329.0, 189.9, "329.0", "189.9 c=1"),
        ],
    ),
]


def esc(s: str) -> str:
    return html.escape(s, quote=True)


def render_svg() -> str:
    parts: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img" aria-label="magneto Prefill and Decode Benchmarks on AMD Radeon AI PRO R9700">',
        f'  <rect width="{W}" height="{H}" fill="{BG}" />',
    ]

    # Header
    parts.extend([
        f'  <rect x="32" y="24" width="408" height="24" rx="12" fill="{CARD_BG}" stroke="{CARD_BORDER}" stroke-width="1" />',
        f'  <circle cx="48" cy="36" r="3.5" fill="{DECODE_C16}" />',
        f'  <text x="60" y="40" font-family=\'{MONO}\' font-size="10.5" font-weight="600" letter-spacing="0.05em" fill="{TEXT_SECONDARY}">AMD RADEON AI PRO R9700 · RDNA 4 (GFX1201) · ROCM 10.2</text>',
        f'  <text x="32" y="82" font-family=\'{SANS}\' font-size="30" font-weight="700" letter-spacing="-0.02em" fill="{TEXT_PRIMARY}">magneto</text>',
        f'  <text x="166" y="82" font-family=\'{SANS}\' font-size="15" font-weight="500" fill="{TEXT_SECONDARY}">Phase 3 + Qwen4 FITQ / DFlash2</text>',
        f'  <text x="32" y="104" font-family=\'{SANS}\' font-size="12.5" fill="{TEXT_MUTED}">Pure C++20 + ROCm/HIP Multi-Architecture Engine · Zero Python · Zero RCCL · Paired Dual-GPU HipGraphs</text>',
        f'  <rect x="914" y="32" width="334" height="26" rx="6" fill="{CARD_BG}" stroke="{CARD_BORDER}" stroke-width="1" />',
        f'  <text x="1236" y="49" text-anchor="end" font-family=\'{MONO}\' font-size="11" font-weight="600" fill="{DECODE_C16}">0 WARNINGS · 1,075 / 1,075 KERNELS 0 SPILLS</text>',
        f'  <text x="1248" y="82" text-anchor="end" font-family=\'{MONO}\' font-size="11" fill="{TEXT_SECONDARY}">100% T=0 BITWISE PARITY · COLD HTTP &amp; NATIVE</text>',
        f'  <text x="1248" y="102" text-anchor="end" font-family=\'{MONO}\' font-size="10.5" fill="{TEXT_MUTED}">1× R9700 · 2× TP=2 · 2× EP=2 · 2× DP=2</text>',
    ])

    # 4 KPI Cards
    card_y = 122
    card_h = 94
    card_gap = 14
    card_w = (1216 - 3 * card_gap) / 4.0
    for idx, card in enumerate(KPI_CARDS):
        cx = 32 + idx * (card_w + card_gap)
        parts.extend([
            f'  <rect x="{cx:.1f}" y="{card_y}" width="{card_w:.1f}" height="{card_h}" rx="8" fill="{CARD_BG}" stroke="{CARD_BORDER}" stroke-width="1" />',
            f'  <rect x="{cx + 1:.1f}" y="{card_y + 1}" width="{card_w - 2:.1f}" height="2" rx="1" fill="{card["accent"]}" />',
            f'  <text x="{cx + 16:.1f}" y="{card_y + 24}" font-family=\'{MONO}\' font-size="10" font-weight="600" letter-spacing="0.04em" fill="{TEXT_SECONDARY}">{esc(card["eyebrow"])}</text>',
            f'  <text x="{cx + 16:.1f}" y="{card_y + 58}" font-family=\'{MONO}\' font-size="27" font-weight="700" fill="{TEXT_PRIMARY}">{esc(card["value"])} <tspan font-family=\'{SANS}\' font-size="12.5" font-weight="500" fill="{TEXT_MUTED}">{esc(card["unit"])}</tspan></text>',
            f'  <text x="{cx + 16:.1f}" y="{card_y + 79}" font-family=\'{SANS}\' font-size="11" fill="{TEXT_SECONDARY}">{esc(card["detail"])}</text>',
        ])

    # Panels
    panel_y = 234
    panel_h = 540
    panel_w = 600
    left_x = 32
    right_x = 648

    # Left panel: Prefill
    parts.extend([
        f'  <rect x="{left_x}" y="{panel_y}" width="{panel_w}" height="{panel_h}" rx="10" fill="{CARD_BG}" stroke="{CARD_BORDER}" stroke-width="1" />',
        f'  <text x="{left_x + 20}" y="{panel_y + 28}" font-family=\'{SANS}\' font-size="15.5" font-weight="600" fill="{TEXT_PRIMARY}">Prefill Throughput <tspan font-family=\'{MONO}\' font-size="12" font-weight="500" fill="{TEXT_MUTED}">(tok/s)</tspan></text>',
        f'  <text x="{left_x + 20}" y="{panel_y + 46}" font-family=\'{SANS}\' font-size="11" fill="{TEXT_MUTED}">Cold 4K &amp; 16K prompt speeds (1K &amp; TTFT annotated)</text>',
        f'  <rect x="{left_x + 422}" y="{panel_y + 18}" width="10" height="10" rx="2" fill="{PREFILL_4K}" />',
        f'  <text x="{left_x + 437}" y="{panel_y + 27}" font-family=\'{MONO}\' font-size="11" fill="{TEXT_SECONDARY}">4K Prompt</text>',
        f'  <rect x="{left_x + 514}" y="{panel_y + 18}" width="10" height="10" rx="2" fill="{PREFILL_16K}" />',
        f'  <text x="{left_x + 529}" y="{panel_y + 27}" font-family=\'{MONO}\' font-size="11" fill="{TEXT_SECONDARY}">16K</text>',
    ])

    bar_x = left_x + 20
    bar_w = panel_w - 40
    prefill_max = 8600.0
    cur_y = panel_y + 72
    for g_idx, (group_title, rows) in enumerate(PREFILL_GROUPS):
        if g_idx > 0:
            cur_y += 10
            parts.append(f'  <line x1="{bar_x}" y1="{cur_y - 12}" x2="{bar_x + bar_w}" y2="{cur_y - 12}" stroke="{CARD_BORDER}" stroke-width="1" />')
        parts.append(
            f'  <text x="{bar_x}" y="{cur_y}" font-family=\'{MONO}\' font-size="10" font-weight="600" letter-spacing="0.06em" fill="{TEXT_MUTED}">{esc(group_title)}</text>'
        )
        cur_y += 20
        for label, v4, v16, main_txt, note_txt in rows:
            w4 = max(4.0, (v4 / prefill_max) * bar_w)
            w16 = max(4.0, (v16 / prefill_max) * bar_w)
            parts.extend([
                f'  <text x="{bar_x}" y="{cur_y}" font-family=\'{SANS}\' font-size="12.5" font-weight="500" fill="{TEXT_PRIMARY}">{esc(label)}</text>',
                f'  <text x="{bar_x + bar_w}" y="{cur_y}" text-anchor="end" font-family=\'{MONO}\' font-size="11.5" font-weight="600" fill="{PREFILL_4K}">{esc(main_txt)} <tspan font-weight="400" fill="{TEXT_MUTED}">({esc(note_txt)})</tspan></text>',
                f'  <rect x="{bar_x}" y="{cur_y + 7}" width="{bar_w}" height="15" rx="3" fill="{TRACK_BG}" />',
                f'  <rect x="{bar_x}" y="{cur_y + 7}" width="{w4:.1f}" height="7" rx="2" fill="{PREFILL_4K}" />',
                f'  <rect x="{bar_x}" y="{cur_y + 16}" width="{w16:.1f}" height="6" rx="2" fill="{PREFILL_16K}" />',
            ])
            cur_y += 50

    # Right panel: Decode
    parts.extend([
        f'  <rect x="{right_x}" y="{panel_y}" width="{panel_w}" height="{panel_h}" rx="10" fill="{CARD_BG}" stroke="{CARD_BORDER}" stroke-width="1" />',
        f'  <text x="{right_x + 20}" y="{panel_y + 28}" font-family=\'{SANS}\' font-size="15.5" font-weight="600" fill="{TEXT_PRIMARY}">Decode Throughput <tspan font-family=\'{MONO}\' font-size="12" font-weight="500" fill="{TEXT_MUTED}">(tok/s)</tspan></text>',
        f'  <text x="{right_x + 20}" y="{panel_y + 46}" font-family=\'{SANS}\' font-size="11" fill="{TEXT_MUTED}">16-stream aggregate (c=16) alongside single-stream (c=1)</text>',
        f'  <rect x="{right_x + 394}" y="{panel_y + 18}" width="10" height="10" rx="2" fill="{DECODE_C16}" />',
        f'  <text x="{right_x + 409}" y="{panel_y + 27}" font-family=\'{MONO}\' font-size="11" fill="{TEXT_SECONDARY}">c=16</text>',
        f'  <rect x="{right_x + 464}" y="{panel_y + 18}" width="10" height="10" rx="2" fill="{DECODE_C1}" />',
        f'  <text x="{right_x + 479}" y="{panel_y + 27}" font-family=\'{MONO}\' font-size="11" fill="{TEXT_SECONDARY}">c=1 / GSM8K</text>',
    ])

    d_bar_x = right_x + 20
    decode_max = 880.0
    cur_y = panel_y + 72
    for g_idx, (group_title, rows) in enumerate(DECODE_GROUPS):
        if g_idx > 0:
            cur_y += 10
            parts.append(f'  <line x1="{d_bar_x}" y1="{cur_y - 12}" x2="{d_bar_x + bar_w}" y2="{cur_y - 12}" stroke="{CARD_BORDER}" stroke-width="1" />')
        parts.append(
            f'  <text x="{d_bar_x}" y="{cur_y}" font-family=\'{MONO}\' font-size="10" font-weight="600" letter-spacing="0.06em" fill="{TEXT_MUTED}">{esc(group_title)}</text>'
        )
        cur_y += 20
        for label, vc16, vc1, main_txt, note_txt in rows:
            wc16 = max(4.0, (vc16 / decode_max) * bar_w)
            wc1 = max(4.0, (vc1 / decode_max) * bar_w)
            parts.extend([
                f'  <text x="{d_bar_x}" y="{cur_y}" font-family=\'{SANS}\' font-size="12.5" font-weight="500" fill="{TEXT_PRIMARY}">{esc(label)}</text>',
                f'  <text x="{d_bar_x + bar_w}" y="{cur_y}" text-anchor="end" font-family=\'{MONO}\' font-size="11.5" font-weight="600" fill="{DECODE_C16}">{esc(main_txt)} <tspan font-weight="400" fill="{TEXT_MUTED}">({esc(note_txt)})</tspan></text>',
                f'  <rect x="{d_bar_x}" y="{cur_y + 7}" width="{bar_w}" height="15" rx="3" fill="{TRACK_BG}" />',
                f'  <rect x="{d_bar_x}" y="{cur_y + 7}" width="{wc16:.1f}" height="7" rx="2" fill="{DECODE_C16}" />',
                f'  <rect x="{d_bar_x}" y="{cur_y + 16}" width="{wc1:.1f}" height="6" rx="2" fill="{DECODE_C1}" />',
            ])
            cur_y += 50

    # Footer
    parts.extend([
        f'  <text x="32" y="798" font-family=\'{MONO}\' font-size="10.5" fill="{TEXT_MUTED}">Phase 3 + Qwen4 FITQ/DFlash2 · Zero Python · Zero RCCL · Native FITQ v1.0, FP8 Safetensors &amp; .dynamo v1</text>',
        f'  <text x="1248" y="798" text-anchor="end" font-family=\'{MONO}\' font-size="10.5" fill="{TEXT_MUTED}">1× &amp; 2× R9700 (32 GiB GDDR6) · Regenerate: python3 tools/render_benchmarks_chart.py</text>',
        "</svg>",
        "",
    ])
    return "\n".join(parts)


def main() -> None:
    OUT_SVG.parent.mkdir(parents=True, exist_ok=True)
    OUT_SVG.write_text(render_svg(), encoding="utf-8")
    print(f"Wrote {OUT_SVG}")


if __name__ == "__main__":
    main()
