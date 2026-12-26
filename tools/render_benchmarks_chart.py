#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = ["resvg-py"]
# ///
"""Render 2x HiDPI docs/assets/benchmarks.png from measured magneto phase results."""

from __future__ import annotations

import html
from pathlib import Path

import resvg_py

ROOT = Path(__file__).resolve().parent.parent
OUT_PNG = ROOT / "docs" / "assets" / "benchmarks.png"

W = 1280
H = 1080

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
        "eyebrow": "QWEN4 · 2× TP=2 3.2bpw MoE34 (P29)",
        "value": "401.8",
        "unit": "BB pk",
        "detail": "528.7 lru · c=16 1,072.2 · final BB 380.1 · 0.960 GSM8K",
        "accent": DECODE_C16,
    },
    {
        "eyebrow": "QWEN4 · 2× TP=2 Prefill Peak (P33)",
        "value": "12,640",
        "unit": "8K tok/s",
        "detail": "3.2bpw 12,640 · FITQ5 12,402* · v1.0.3 12,055",
        "accent": PREFILL_4K,
    },
    {
        "eyebrow": "QWEN4 · 1× 3.2bpw MoE34 (P29)",
        "value": "333.5",
        "unit": "BB tok/s",
        "detail": "+15.6 vs P28 · 429.3 lru · c=16 777.5 · 0.960 GSM8K",
        "accent": DECODE_C1,
    },
    {
        "eyebrow": "NEMOCHONK-NANO-95B · 2× TP=2 (W6)",
        "value": "7,169",
        "unit": "PF tok/s",
        "detail": "247.4 MTP · 6.5–7.2× Prefix Cache · 0.960 GSM8K",
        "accent": PREFILL_4K,
    },
]

PREFILL_GROUPS = [
    (
        "QWEN4-35B-A3B · PHASE 33 / 29 (NATIVE, TOK/S)",
        [
            ("2× TP=2 3.2bpw MoE34 (P33)", 11918, 11685, "11,918 / 11,685*", "8K 12,640 · 1× 8.9K"),
            ("2× TP=2 FITQ 5.00bpw (P33)", 11817, 9430, "11,817 / 9,430*", "8K 12,402* · 4K 11,817"),
            ("2× TP=2 FITQ v1.0.3 (P33)", 11487, 11670, "11,487 / 11,670", "8K 12,055 · 16K 11,670"),
            ("1× FITQ v1.0.3 (P33)", 8208, 7574, "8,208 / 7,574", "2K 8,532 · 8K 7,895"),
        ],
    ),
    (
        "NEMOCHONK-NANO-95B-A7B · 2× TP=2 (PHASE 2 W6 vs PHASE 1)",
        [
            ("2× TP=2 FP8+MXFP4+FP8 KV (W6)", 6827, 6020, "6,827 / 6,020", "1K 7,169 (8.3× P1) · 6.5–7.2× RAM/SSD cache"),
            ("2× TP=2 BF16+MXFP4 Baseline (P1)", 830, 810, "830 / 810", "1K 864 · eager bf16"),
        ],
    ),
    (
        "MUSE-GLIMMER-1.5-30B-NVFP4 · 2× TP=2 (PHASE 3 vs PHASE 2)",
        [
            ("2× TP=2 DFlash-2 k=15 (P3)", 1960, 1936, "1,960 / 1,936", "marg 2,404 / 2,005 · 2.09s TTFT"),
            ("2× TP=2 DFlash-2 k=15 (P2)", 297, 0, "297* / —", "serial KV · 12.20s 4K TTFT"),
        ],
    ),
    (
        "INKLING-2-MINI · ZERO REGRESSION (8B / 6H / P4C)",
        [
            ("2× EP=2 FITQ 2.89 (native 8B)", 8565, 7904, "8,565 / 7,904", "100% HG · 12/12 T=0"),
            ("2× EP=2 FITQ 2.89 (HTTP P4C)", 7641, 7462, "7,641 / 7,462", "srv 8,095 · 0.54s TTFT"),
            ("1× turbo-v5 .dynamo (HTTP)", 6261, 6338, "6,261 / 6,338", "0.66s 4K TTFT"),
            ("2× DP=2 FITQ 2.89 (HTTP)", 6001, 6139, "6,001 / 6,139", "0.69s 4K TTFT"),
        ],
    ),
]

DECODE_GROUPS = [
    (
        "QWEN4-35B-A3B · PHASE 33 / 29 (NATIVE / BB, TOK/S)",
        [
            ("2× TP=2 3.2bpw (c=16/df P33)", 1072.2, 522.8, "1,072.2*", "504* c=4 · 523 lru · BB 401.8 pk (P29)"),
            ("1× 3.2bpw MoE34 (c=16 / BB P29)", 777.5, 333.5, "777.5", "406.9 c=4 · 429.3 lru · BB 333.5"),
            ("2× TP=2 FITQ v1.0.3 (c=16 / lru P33)", 896.1, 414.9, "896.1", "415 lru · BB 312.1 (16.8ms) · 0.960"),
            ("1× FITQ v1.0.3 (c=16 / lru P33)", 623.1, 295.0, "623.1", "295 lru · BB 236.6 · 69ms TTFT"),
        ],
    ),
    (
        "NEMOCHONK-NANO-95B-A7B · 2× TP=2 (PHASE 2 W6)",
        [
            ("2× TP=2 FP8+MTP k=3 (c=16* / c=1)", 509.6, 247.4, "509.6*", "247.4 c=1 · 446.9 c=4 · 4K 213.4 · 16K 190.7"),
            ("2× TP=2 FP8+MXFP4 off (c=16 / c=1)", 633.1, 132.2, "633.1", "385.9 c=4 · 132.2 c=1 · 16K 120.2"),
        ],
    ),
    (
        "MUSE-GLIMMER-1.5-30B-NVFP4 · 2× TP=2 (PHASE 3 vs PHASE 2)",
        [
            ("2× TP=2 DFlash-2 k=15 (P3)", 172.8, 91.0, "172.8", "BB 91.0 · 4K 52.6 (3.7×) · 0.960"),
            ("2× TP=2 DFlash-2 k=15 (P2)", 113.7, 14.4, "113.7", "1K 38.9 · 4K 14.4 · serial KV"),
        ],
    ),
    (
        "INKLING-2-MINI · ZERO REGRESSION (8B / 6H / P4C)",
        [
            ("2× EP=2 FITQ 2.89 (native 6H / 8B)", 918.0, 259.6, "918.0", "847.8 8B · 178.3 sust df · 100% HG"),
            ("1× FITQ 2.89 (native)", 679.9, 184.2, "679.9", "184.2 c=1 df · 356.8 burst"),
            ("2× DP=2 FITQ 2.89 (HTTP)", 498.6, 169.2, "498.6", "169.2 c=1 · 1.40s TTFT"),
            ("2× EP=2 FITQ 2.89 (HTTP P4C)", 399.5, 275.0, "399.5", "275.0 GSM8K (0.960)"),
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
        f'  <text x="166" y="82" font-family=\'{SANS}\' font-size="15" font-weight="500" fill="{TEXT_SECONDARY}">Dual R9700 · Qwen4-35B, NemoChonk-95B, Muse-Glimmer-1.5-30B &amp; Inkling-2-Mini</text>',
        f'  <text x="32" y="104" font-family=\'{SANS}\' font-size="12.5" fill="{TEXT_MUTED}">Pure C++20 + ROCm/HIP · Zero Python · Qwen4 BB 401.8 · NemoChonk 95B 247.4 MTP / 7.2K PF · Muse-Glimmer BB 91.0</text>',
        f'  <rect x="892" y="32" width="356" height="26" rx="6" fill="{CARD_BG}" stroke="{CARD_BORDER}" stroke-width="1" />',
        f'  <text x="1236" y="49" text-anchor="end" font-family=\'{MONO}\' font-size="11" font-weight="600" fill="{DECODE_C16}">0 WARNINGS · 4,832 KERNELS 0 SPILLS</text>',
        f'  <text x="1248" y="82" text-anchor="end" font-family=\'{MONO}\' font-size="11" fill="{TEXT_SECONDARY}">0.960 GSM8K (ALL TIERS) · 100% T=0 BITWISE PARITY</text>',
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
    panel_h = 798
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
    prefill_max = 13000.0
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
            w16 = max(4.0, (v16 / prefill_max) * bar_w) if v16 > 0 else 0.0
            parts.extend([
                f'  <text x="{bar_x}" y="{cur_y}" font-family=\'{SANS}\' font-size="12.5" font-weight="500" fill="{TEXT_PRIMARY}">{esc(label)}</text>',
                f'  <text x="{bar_x + bar_w}" y="{cur_y}" text-anchor="end" font-family=\'{MONO}\' font-size="11.5" font-weight="600" fill="{PREFILL_4K}">{esc(main_txt)} <tspan font-weight="400" fill="{TEXT_MUTED}">({esc(note_txt)})</tspan></text>',
                f'  <rect x="{bar_x}" y="{cur_y + 7}" width="{bar_w}" height="15" rx="3" fill="{TRACK_BG}" />',
                f'  <rect x="{bar_x}" y="{cur_y + 7}" width="{w4:.1f}" height="7" rx="2" fill="{PREFILL_4K}" />',
            ])
            if w16 > 0.0:
                parts.append(f'  <rect x="{bar_x}" y="{cur_y + 16}" width="{w16:.1f}" height="6" rx="2" fill="{PREFILL_16K}" />')
            cur_y += 50

    # Right panel: Decode
    parts.extend([
        f'  <rect x="{right_x}" y="{panel_y}" width="{panel_w}" height="{panel_h}" rx="10" fill="{CARD_BG}" stroke="{CARD_BORDER}" stroke-width="1" />',
        f'  <text x="{right_x + 20}" y="{panel_y + 28}" font-family=\'{SANS}\' font-size="15.5" font-weight="600" fill="{TEXT_PRIMARY}">Decode Throughput <tspan font-family=\'{MONO}\' font-size="12" font-weight="500" fill="{TEXT_MUTED}">(tok/s)</tspan></text>',
        f'  <text x="{right_x + 20}" y="{panel_y + 46}" font-family=\'{SANS}\' font-size="11" fill="{TEXT_MUTED}">Batched aggregate (c=8 / c=16) alongside single-stream (c=1)</text>',
        f'  <rect x="{right_x + 394}" y="{panel_y + 18}" width="10" height="10" rx="2" fill="{DECODE_C16}" />',
        f'  <text x="{right_x + 409}" y="{panel_y + 27}" font-family=\'{MONO}\' font-size="11" fill="{TEXT_SECONDARY}">batch</text>',
        f'  <rect x="{right_x + 464}" y="{panel_y + 18}" width="10" height="10" rx="2" fill="{DECODE_C1}" />',
        f'  <text x="{right_x + 479}" y="{panel_y + 27}" font-family=\'{MONO}\' font-size="11" fill="{TEXT_SECONDARY}">c=1 / GSM8K</text>',
    ])

    d_bar_x = right_x + 20
    decode_max = 1150.0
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
        f'  <text x="32" y="1058" font-family=\'{MONO}\' font-size="10.5" fill="{TEXT_MUTED}">Zero Python · Zero RCCL · 11/11 CPU &amp; 13/13 GPU PASS · 100% T=0 &amp; GSM8K 0.960</text>',
        f'  <text x="1248" y="1058" text-anchor="end" font-family=\'{MONO}\' font-size="10.5" fill="{TEXT_MUTED}">1× &amp; 2× R9700 (32 GiB GDDR6) · Regenerate: uv run tools/render_benchmarks_chart.py</text>',
        "</svg>",
        "",
    ])
    return "\n".join(parts)


def main() -> None:
    OUT_PNG.parent.mkdir(parents=True, exist_ok=True)
    png_bytes = bytes(resvg_py.svg_to_bytes(svg_string=render_svg(), zoom=2.0))
    OUT_PNG.write_bytes(png_bytes)
    print(f"Wrote {OUT_PNG} ({len(png_bytes):,} bytes)")


if __name__ == "__main__":
    main()
