import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from app.embeddings import Embedder
from app.parser import ParseError, StruckOffEvent, UpsertEvent, build_embedding_input, parse_event

MODELS = [
    ("English-only baseline", "BAAI/bge-small-en-v1.5"),
    ("Multilingual (selected)", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"),
]

_MALAY_MARKERS = (
    " dan ",
    " untuk ",
    " di ",
    "perkhidmatan",
    "pengeluaran",
    "pengilangan",
    "penghantaran",
    "kedai",
    "restoran",
    "klinik",
    "ladang",
    "penternakan",
    "kontraktor",
    "perunding",
    "agensi",
    "hotel butik",
    "pusat tuisyen",
    "tadika",
    "pembangunan",
    "penjualan",
    "pengubahsuaian",
    "kerja-kerja",
    "farmasi",
    "pembekalan",
    "barangan",
    "perubatan",
    "runcit",
    "sejuk beku",
    "mengusahakan",
)


@dataclass(slots=True)
class CompanySnapshot:
    registration_number: str
    company_name: str
    nature_of_business: str | None
    industry: str | None
    state: str | None
    embed_text: str
    lang: str


def detect_language(text: str) -> str:
    padded = f" {text.lower()} "
    return "ms" if any(marker in padded for marker in _MALAY_MARKERS) else "en"


def load_active_companies(feed_path: Path) -> list[CompanySnapshot]:
    latest_upsert: dict[str, UpsertEvent] = {}
    latest_ts: dict[str, object] = {}
    status: dict[str, str] = {}

    for raw in feed_path.read_bytes().splitlines():
        try:
            event = parse_event(raw)
        except ParseError:
            continue
        reg = event.registration_number
        if reg in latest_ts and event.updated_at < latest_ts[reg]:
            continue
        latest_ts[reg] = event.updated_at
        if isinstance(event, StruckOffEvent):
            status[reg] = "struck_off"
        else:
            latest_upsert[reg] = event
            status[reg] = "active"

    companies: list[CompanySnapshot] = []
    for reg in sorted(latest_upsert):
        if status.get(reg) != "active":
            continue
        ev = latest_upsert[reg]
        embed_text, _, _ = build_embedding_input(ev)
        companies.append(
            CompanySnapshot(
                registration_number=reg,
                company_name=ev.company_name,
                nature_of_business=ev.nature_of_business,
                industry=ev.industry,
                state=ev.state,
                embed_text=embed_text,
                lang=detect_language(embed_text),
            )
        )
    return companies


def evaluate_model(
    label: str,
    model_name: str,
    companies: list[CompanySnapshot],
    k: int = 4,
) -> dict[str, object]:
    t0 = time.perf_counter()
    embedder = Embedder(model_name)
    unique_texts = sorted({c.embed_text for c in companies})
    t_embed_start = time.perf_counter()
    unique_vecs = embedder.embed_batch(unique_texts)
    t_unique = time.perf_counter() - t_embed_start

    text_to_vec = {txt: unique_vecs[i] for i, txt in enumerate(unique_texts)}
    matrix = np.vstack([text_to_vec[c.embed_text] for c in companies])
    total_time = time.perf_counter() - t0

    sim = matrix @ matrix.T
    np.fill_diagonal(sim, -np.inf)
    topk_idx = np.argpartition(-sim, kth=k, axis=1)[:, :k]
    row_indices = np.arange(len(companies))[:, None]
    topk_scores = sim[row_indices, topk_idx]
    order = np.argsort(-topk_scores, axis=1)
    topk_idx = topk_idx[row_indices, order]
    topk_scores = topk_scores[row_indices, order]

    overall_hits, overall_total = 0, 0
    en_hits, en_total = 0, 0
    ms_hits, ms_total = 0, 0
    cross_same_hits, cross_wrong_hits, cross_queries = 0, 0, 0

    for i, company in enumerate(companies):
        if company.industry is None:
            continue
        cross_queries += 1
        has_cross_same = False
        has_cross_wrong = False
        for j in topk_idx[i]:
            neighbor = companies[j]
            if neighbor.industry is None:
                continue
            same = neighbor.industry == company.industry
            overall_total += 1
            overall_hits += int(same)
            if company.lang == "en":
                en_total += 1
                en_hits += int(same)
            else:
                ms_total += 1
                ms_hits += int(same)
            if neighbor.lang != company.lang:
                if same:
                    has_cross_same = True
                else:
                    has_cross_wrong = True
        cross_same_hits += int(has_cross_same)
        cross_wrong_hits += int(has_cross_wrong)

    reg_to_idx = {c.registration_number: i for i, c in enumerate(companies)}
    examples: dict[str, list[tuple[CompanySnapshot, float]]] = {}
    for target_reg in ("SYN-001550", "SYN-000670"):
        idx = reg_to_idx[target_reg]
        examples[target_reg] = [
            (companies[j], float(topk_scores[idx, pos])) for pos, j in enumerate(topk_idx[idx])
        ]

    return {
        "label": label,
        "model_name": model_name,
        "unique_texts": len(unique_texts),
        "unique_embed_s": t_unique,
        "total_s": total_time,
        "p_at_4_overall": overall_hits / overall_total,
        "p_at_4_en": en_hits / en_total,
        "p_at_4_ms": ms_hits / ms_total,
        "cross_same_rate": cross_same_hits / cross_queries,
        "cross_wrong_rate": cross_wrong_hits / cross_queries,
        "examples": examples,
    }


def main() -> None:
    feed_path = Path("data/feed.jsonl")
    companies = load_active_companies(feed_path)
    en_count = sum(1 for c in companies if c.lang == "en")
    ms_count = len(companies) - en_count
    print(f"Active companies: {len(companies)} (EN={en_count}, MS={ms_count})")
    print()

    results = [evaluate_model(label, name, companies) for label, name in MODELS]

    print(
        f"{'Model':<48} {'P@4 All':>8} {'P@4 EN':>8} {'P@4 MS':>8} "
        f"{'X-Same':>8} {'X-Wrong':>8} {'Embed(s)':>9}"
    )
    print("-" * 105)
    for r in results:
        print(
            f"{r['model_name']:<48} "
            f"{r['p_at_4_overall']:>7.1%} "
            f"{r['p_at_4_en']:>7.1%} "
            f"{r['p_at_4_ms']:>7.1%} "
            f"{r['cross_same_rate']:>7.1%} "
            f"{r['cross_wrong_rate']:>7.1%} "
            f"{r['unique_embed_s']:>8.2f}s"
        )

    reg_map = {c.registration_number: c for c in companies}
    for target_reg in ("SYN-001550", "SYN-000670"):
        target = reg_map[target_reg]
        print(
            f"\n=== Top-4 for {target_reg} ({target.company_name} | "
            f"{target.industry} | {target.nature_of_business}) ==="
        )
        for r in results:
            print(f"  [{r['model_name']}]")
            for nbr, score in r["examples"][target_reg]:
                print(
                    f"    {score:.4f} | {nbr.registration_number} | {nbr.company_name} | "
                    f"{nbr.industry} | {nbr.nature_of_business}"
                )


if __name__ == "__main__":
    main()
