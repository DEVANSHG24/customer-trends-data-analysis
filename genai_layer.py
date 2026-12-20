"""GenAI insight layer for the Customer Behavior Analysis project.

Rule: Python computes every number; the LLM only writes text around those numbers.
An automated checker then pulls every figure out of the LLM's text and verifies it
against the source facts.

Contents
  build_facts()      -> the computed KPIs the LLM is allowed to use
  extract_figures()  -> every number found in a piece of text
  verify_text()      -> which figures match the facts (allowing sensible rounding)
  PROMPTS            -> baseline and grounded prompt versions, two tasks
  call_groq()        -> one request to the Groq API (free tier), with retries
  run_evaluation()   -> models x prompt versions x tasks x runs, saved to genai_outputs/
"""
import json
import os
from decimal import Decimal, ROUND_HALF_UP
import re
import time

import numpy as np
import pandas as pd
from scipy import stats

DATA_FILE = "customer_segments.csv"
OUT_DIR = "genai_outputs"
PREFERRED_MODELS = ["openai/gpt-oss-120b", "llama-3.3-70b-versatile", "openai/gpt-oss-20b",
                    "llama-3.1-8b-instant"]
MODELS = PREFERRED_MODELS[:2]
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS_URL = "https://api.groq.com/openai/v1/models"
_NOT_CHAT = ("whisper", "tts", "guard", "playai", "orpheus", "distil", "compound", "embed")
PERSONA_ORDER = ["Rising Regulars", "High-Value Loyalists", "Loyal Bargain Shoppers", "Occasional Shoppers"]


def build_facts(path=DATA_FILE):
    """Compute every figure the LLM may mention, from the segmented data."""
    seg = pd.read_csv(path)
    n = len(seg)
    proj_total = seg["projected_annual_revenue"].sum()

    def share_yes(s):
        return round((s == "Yes").mean() * 100, 1)

    personas = []
    strategy = {
        "Rising Regulars": ("Convert to loyalists: subscription onboarding, milestone rewards",
                            "Small time-limited welcome offers, phased out"),
        "High-Value Loyalists": ("VIP tier: early access, free express shipping",
                                 "Reduce blanket discounts; use non-price perks"),
        "Loyal Bargain Shoppers": ("Loyalty points and personalised picks",
                                   "Minimum-spend offers and bundles to grow basket size"),
        "Occasional Shoppers": ("Win-back reminders before peak seasons",
                                "Targeted offers that trigger an extra purchase"),
    }
    for rank, name in enumerate(PERSONA_ORDER, start=1):
        g = seg[seg["persona"] == name]
        personas.append({
            "persona": name,
            "priority_rank": rank,
            "customers": int(len(g)),
            "customer_share_pct": round(len(g) / n * 100, 1),
            "avg_order_value_usd": round(g["purchase_amount"].mean(), 2),
            "purchases_per_year": round(g["purchases_per_year"].mean(), 1),
            "previous_purchases_avg": round(g["previous_purchases"].mean(), 1),
            "share_of_dataset_revenue_pct": round(g["purchase_amount"].sum() / seg["purchase_amount"].sum() * 100, 1),
            "share_of_projected_annual_revenue_pct": round(g["projected_annual_revenue"].sum() / proj_total * 100, 1),
            "annual_value_per_customer_usd": round(g["projected_annual_revenue"].mean()),
            "discount_rate_pct": share_yes(g["discount_applied"]),
            "subscription_rate_pct": share_yes(g["subscription_status"]),
            "retention_strategy": strategy[name][0],
            "discount_strategy": strategy[name][1],
        })

    def welch(col):
        yes = seg.loc[seg[col] == "Yes", "purchase_amount"]
        no = seg.loc[seg[col] == "No", "purchase_amount"]
        return {
            "rate_pct": share_yes(seg[col]),
            "avg_order_with_usd": round(yes.mean(), 2),
            "avg_order_without_usd": round(no.mean(), 2),
            "p_value": round(stats.ttest_ind(yes, no, equal_var=False).pvalue, 2),
        }

    cat = seg.groupby("category")["purchase_amount"].sum().sort_values(ascending=False)
    items = seg.groupby("item_purchased").agg(revenue=("purchase_amount", "sum"), rating=("review_rating", "mean"))
    items["revenue_rank"] = items["revenue"].rank(ascending=False, method="min")
    items["rating_rank"] = items["rating"].rank(method="min")
    flagged = items[(items["revenue_rank"] <= 10) & (items["rating_rank"] <= 10)].sort_values("revenue_rank")

    ranked = seg["projected_annual_revenue"].sort_values(ascending=False)
    bargain = seg[seg["persona"] == "Loyal Bargain Shoppers"]
    sigma = bargain["purchase_amount"].std()
    z = stats.norm.ppf(0.975) + stats.norm.ppf(0.80)
    n_per_group = int(np.ceil(2 * sigma ** 2 * z ** 2 / 3.0 ** 2))

    rng = np.random.default_rng(42)
    values = seg["projected_annual_revenue"].to_numpy()
    boots = np.array([rng.choice(values, size=len(values), replace=True).sum() for _ in range(2000)])
    ci_low, ci_high = np.percentile(boots, [2.5, 97.5])

    return {
        "dataset": {"customers": n, "personas": 4, "revenue_in_dataset_usd": int(seg["purchase_amount"].sum()),
                    "avg_order_value_usd": round(seg["purchase_amount"].mean(), 2),
                    "avg_rating": round(seg["review_rating"].mean(), 2)},
        "revenue_by_category_pct": {k: round(v / cat.sum() * 100, 1) for k, v in cat.items()},
        "projection": {"projected_annual_revenue_usd": int(round(proj_total)),
                       "ci95_low_usd": int(round(ci_low)), "ci95_high_usd": int(round(ci_high)),
                       "top_customer_group_pct": 20,
                       "top_20pct_customers_share_pct": round(ranked.head(int(n * 0.2)).sum() / proj_total * 100, 1)},
        "discounts": welch("discount_applied"),
        "subscriptions": welch("subscription_status"),
        "best_sellers_with_low_ratings": {"count_in_top_10": int(len(flagged)), "products": list(flagged.index)},
        "personas": personas,
        "ab_test_min_spend_offer": {"persona": "Loyal Bargain Shoppers",
                                    "offer": "Spend $60 or more, get free shipping", "spend_threshold_usd": 60,
                                    "minimum_detectable_effect_usd": 3,
                                    "customers_per_group": n_per_group, "duration_weeks": 3,
                                    "break_even_lift_usd": 5, "significance_level_pct": 5, "power_pct": 80},
    }


def _numbers_in(obj, key=""):
    """Every number in the facts as (value, kind), where kind is 'pct', 'usd' or 'num'."""
    if isinstance(obj, bool):
        return []
    if isinstance(obj, (int, float, np.integer, np.floating)):
        kind = "pct" if key.endswith("_pct") else "usd" if key.endswith("_usd") else "num"
        return [(float(obj), kind)]
    if isinstance(obj, dict):
        return [x for k, v in obj.items() for x in _numbers_in(v, k if not key.endswith("_pct") else key)]
    if isinstance(obj, (list, tuple)):
        return [x for v in obj for x in _numbers_in(v, key)]
    return []


REFERENCE_VALUES = [(95.0, "pct"), (10.0, "num")]
_NUM = re.compile(
    r"(?<![\w.])(?P<neg>-)?(?P<cur>\$)?(?P<num>\d{1,3}(?:,\d{3})+|\d+)(?P<dec>\.\d+)?"
    r"(?P<suf>\s?(?:%|percent\b|[KkMm]\b|million\b|thousand\b))?"
)
_LIST_MARKER = re.compile(r"^\s*(?:\d+[.)]|#+)\s+", re.MULTILINE)


def extract_figures(text):
    """Return every figure in the text as dicts: the text matched, its value, and the rounding tolerance."""
    clean = _LIST_MARKER.sub(" ", text)
    figures = []
    for m in _NUM.finditer(clean):
        if re.match(r"\s*-?\s*words?\b", clean[m.end():], re.IGNORECASE):
            continue
        digits = m.group("num").replace(",", "")
        decimals = len(m.group("dec")) - 1 if m.group("dec") else 0
        value = float(digits + (m.group("dec") or ""))
        suffix = (m.group("suf") or "").strip().lower()
        mult = 1e6 if suffix in ("m", "million") else 1e3 if suffix in ("k", "thousand") else 1
        kind = "pct" if suffix in ("%", "percent") else "usd" if m.group("cur") else "plain"
        figures.append({"text": m.group(0).strip(), "value": value * mult, "kind": kind,
                        "decimals": decimals, "mult": mult})
    return figures


def verify_text(text, facts):
    """Check each figure in the text against the facts, allowing for the rounding the text used."""
    allowed = _numbers_in(facts) + REFERENCE_VALUES
    results = []
    for f in extract_figures(text):
        claimed = Decimal(str(abs(f["value"]) / f["mult"])).quantize(Decimal(1).scaleb(-f["decimals"]))
        ok = any(
            Decimal(str(abs(v) / f["mult"])).quantize(Decimal(1).scaleb(-f["decimals"]), rounding=ROUND_HALF_UP) == claimed
            for v, kind in allowed if f["kind"] == "plain" or f["kind"] == kind)
        results.append({**f, "verified": ok})
    return results


TASKS = {
    "executive_summary": (
        "Write an executive summary of about 150 words for the Head of Marketing: "
        "the 3 most important findings and 3 recommended actions."
    ),
    "campaign_drafts": (
        "For each of the 4 personas, write a short email campaign draft that follows that persona's "
        "retention and discount strategy: a subject line and a 2-3 sentence body. Put the persona name "
        "as a heading above each draft."
    ),
}

PROMPTS = {
    "baseline": {
        "system": "You are a helpful marketing analytics assistant for a retail company.",
        "user": "Here are the results of our customer analysis:\n\n{facts}\n\nTask: {task}",
    },
    "grounded": {
        "system": (
            "You are a marketing analytics assistant for a retail company. Follow these rules exactly:\n"
            "1. Use only numbers that appear in the FACTS. Copy them as given; you may round them, "
            "but never change their meaning.\n"
            "2. Never calculate new numbers: no sums, differences, ratios, multiples or growth rates.\n"
            "3. Never invent offers, discount amounts, prices, deadlines, dates or quantities. If a "
            "campaign needs one, write a placeholder in square brackets, such as [offer] or [deadline].\n"
            "4. If something is not in the FACTS, do not state it as a fact.\n"
            "5. Do not use numbered lists; use short paragraphs or bullet points."
        ),
        "user": "FACTS (JSON):\n{facts}\n\nTask: {task}",
    },
}


def build_messages(version, task, facts):
    p = PROMPTS[version]
    return [{"role": "system", "content": p["system"]},
            {"role": "user", "content": p["user"].format(facts=json.dumps(facts, indent=1), task=TASKS[task])}]


def call_groq(model, messages, temperature=0.5, max_tokens=2000, api_key=None, retries=8):
    """One chat completion from Groq, retrying on rate limits. Returns (text, seconds)."""
    import requests
    key = api_key or os.getenv("GROQ_API_KEY")
    if not key:
        raise RuntimeError("Set the GROQ_API_KEY environment variable first.")
    payload = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}
    if model.startswith("openai/gpt-oss"):
        payload["reasoning_effort"] = "low"
    wait = 10
    for _ in range(retries):
        start = time.time()
        r = requests.post(GROQ_URL, headers={"Authorization": f"Bearer {key}"}, json=payload, timeout=120)
        took = time.time() - start
        if r.status_code == 200:
            return r.json()["choices"][0]["message"]["content"] or "", took
        if r.status_code == 400 and "reasoning_effort" in payload:
            payload.pop("reasoning_effort")
            continue
        if r.status_code in (429, 500, 502, 503):
            pause = float(r.headers.get("retry-after", wait))
            print(f"    rate limited or busy ({r.status_code}); waiting {pause:.0f}s")
            time.sleep(pause)
            wait = min(wait * 2, 90)
            continue
        raise RuntimeError(f"Groq API error {r.status_code}: {r.text[:300]}")
    raise RuntimeError("Gave up after repeated rate limits; try again later.")


def available_models(api_key=None):
    """Ask Groq which models this account can use."""
    import requests
    key = api_key or os.getenv("GROQ_API_KEY")
    r = requests.get(GROQ_MODELS_URL, headers={"Authorization": f"Bearer {key}"}, timeout=60)
    if r.status_code != 200:
        raise RuntimeError(f"Could not list models ({r.status_code}): {r.text[:300]}")
    return sorted(m["id"] for m in r.json().get("data", []) if m.get("active", True))


def pick_models(n=2, api_key=None):
    """The first n preferred models this account can access; if fewer, any other chat model."""
    avail = available_models(api_key)
    chosen = [m for m in PREFERRED_MODELS if m in avail]
    others = [m for m in avail if m not in chosen and not any(w in m.lower() for w in _NOT_CHAT)]
    chosen = (chosen + others)[:n]
    if not chosen:
        raise RuntimeError(f"No chat models available to this account. Models listed: {avail}")
    return chosen, avail


def run_evaluation(facts, runs=5, models=MODELS, versions=("baseline", "grounded"),
                   client=call_groq, out_dir=OUT_DIR, pause=2.0):
    """Every model x prompt version x task, `runs` times. Saves each output and its check."""
    os.makedirs(out_dir, exist_ok=True)
    records = []
    total = len(models) * len(versions) * len(TASKS) * runs
    done = 0
    for model in models:
        for version in versions:
            for task in TASKS:
                for run in range(1, runs + 1):
                    done += 1
                    print(f"[{done}/{total}] {model} | {version} | {task} | run {run}")
                    text, took = client(model, build_messages(version, task, facts))
                    checked = verify_text(text, facts)
                    records.append({"model": model, "prompt": version, "task": task, "run": run,
                                    "seconds": round(took, 2), "text": text,
                                    "figures": len(checked), "verified": sum(c["verified"] for c in checked),
                                    "unverified": [c["text"] for c in checked if not c["verified"]]})
                    time.sleep(pause)
    with open(os.path.join(out_dir, "runs.json"), "w", encoding="utf-8") as f:
        json.dump({"facts": facts, "records": records}, f, indent=1, ensure_ascii=False)
    summary = summarise(records)
    summary.to_csv(os.path.join(out_dir, "summary.csv"))
    return records, summary


def rescore(records, facts):
    """Re-run the checker on saved outputs (no new model calls), e.g. after improving the checker."""
    out = []
    for r in records:
        checked = verify_text(r["text"], facts)
        out.append({**r, "figures": len(checked), "verified": sum(c["verified"] for c in checked),
                    "unverified": [c["text"] for c in checked if not c["verified"]]})
    return out


def summarise(records):
    df = pd.DataFrame(records)
    g = df.groupby(["prompt", "model"]).agg(
        outputs=("text", "count"), figures=("figures", "sum"), verified=("verified", "sum"),
        fully_grounded_outputs=("unverified", lambda s: sum(len(u) == 0 for u in s)),
        avg_seconds=("seconds", "mean"))
    g["figures_verified_pct"] = (g["verified"] / g["figures"] * 100).round(1)
    g["fully_grounded_pct"] = (g["fully_grounded_outputs"] / g["outputs"] * 100).round(1)
    return g


if __name__ == "__main__":
    facts = build_facts()
    models, avail = pick_models()
    print("Models your account can use:", ", ".join(avail))
    print("Evaluating with:", ", ".join(models), "\n")
    records, summary = run_evaluation(facts, models=models)
    print(summary)
    df = pd.DataFrame(records)
    for v in ("baseline", "grounded"):
        d = df[df["prompt"] == v]
        print(f"{v}: {d['verified'].sum()}/{d['figures'].sum()} figures verified "
              f"= {d['verified'].sum() / max(d['figures'].sum(), 1) * 100:.1f}%")
    print(f"Saved to {OUT_DIR}/runs.json and {OUT_DIR}/summary.csv")
