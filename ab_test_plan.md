# A/B test plan: minimum-spend offer for Loyal Bargain Shoppers

**Status:** Design only. This is a public synthetic dataset with no live customers, so the sample sizes and durations below come from the data and are checked by simulation, but no test has been run.
**Full analysis:** notebook Section 6 · **SQL:** queries Q20-Q23 · **Calculator:** Excel sheet "Power Calculator"

## 1. Why test
The segmentation found that **Loyal Bargain Shoppers** buy often (about 20 times a year) but spend only **$37 per order**. A what-if estimate suggests +$10 per order would add about **$192K a year**, but that uplift is an assumption. Discounts in this dataset do **not** raise order value, so a new offer has to prove itself before rollout.

## 2. Design
| Item | Decision |
|---|---|
| Treatment | "Spend $60 or more, get free shipping", shown only to treatment customers (email/app) |
| Control | Normal experience |
| Population and split | 937 Loyal Bargain Shoppers, 50/50 at customer level, stratified by buying frequency |
| Primary metric | Average order value (AOV) per customer during the test |
| Secondary metrics | Share of customers who order; revenue per assigned customer; orders per customer |
| Guardrails | Profit after offer cost; review rating; unsubscribes |
| Hypotheses | H0: no change in AOV · H1: AOV differs (two-sided) |
| α / power / MDE | 5% / 80% / +$3 per order |

## 3. Sample size and duration
- Order values vary by about **±$11.38** (standard deviation) in this persona.
- **226 customers per group** (452 total) are needed to detect +$3. Smallest detectable effect using the whole persona: **$2.08**.
- Expected customers with at least one order: about 136 per group after 1 week, 214 after 2, **263 after 3** → **run for 3 full weeks**.
- **Simulation check (2,000 runs):** 81% of tests detected a true +$3 effect (formula: 80%); 4% gave a false positive with no real effect (target: 5%).

## 4. Before the test starts
- Assign groups deterministically by hashing `customer_id` with the experiment name (SQL Q20).
- Check the split is 50/50 (sample ratio mismatch chi-square, SQL Q21) and that groups are balanced (all standardised mean differences < 0.1). If not, re-randomise under this pre-agreed rule.

## 5. Decision rule (agreed in advance)
Break-even lift = offer cost per order ÷ gross margin = $2.00 ÷ 40% = **$5.00** *(cost and margin are assumptions to confirm with finance)*.

| Result | Decision |
|---|---|
| p < 0.05 **and** lift ≥ $5.00 | **Launch** to all Loyal Bargain Shoppers |
| p < 0.05 but lift < $5.00 | Offer works but loses money → redesign (higher threshold or cheaper perk) |
| p ≥ 0.05 | Don't launch |

Analyse **once**, at the end of week 3 (no early stopping). Read guardrails and secondary metrics before deciding.

## 6. Risks and mitigations
| Risk | Mitigation |
|---|---|
| Peeking at results early | Fixed sample size and end date; single analysis |
| Novelty effect | At least 2 full weeks; compare week 1 with weeks 2-3 |
| AOV only counts customers who ordered | Also report revenue per *assigned* customer (SQL Q23) |
| Spillover to control | Offer only in personal channels |
| Holiday or sale periods | Schedule outside major sale periods |

## 7. Second test considered: removing discounts for High-Value Loyalists
This is a non-inferiority test ("revenue drops by less than 10%"). It needs about **1,400-2,000 customers per group**, but only **468** are available; even a 12-week test can only rule out drops larger than about 17%. **Recommendation:** don't A/B test it. Use a **staged rollout** (start with about 20% of the persona and monitor weekly), or use variance reduction (CUPED) once transaction history with dates is available.
