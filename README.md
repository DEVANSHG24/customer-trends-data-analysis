# Customer Shopping Behavior Analysis & Segmentation

End-to-end analysis of 3,900 retail customers: data cleaning, exploratory analysis, RFM + K-means segmentation, annual revenue projection, an A/B test design and a fact-checked GenAI insight layer.

**Tools:** Python (Pandas, NumPy, SciPy, scikit-learn, Matplotlib) · PostgreSQL · Excel · Power BI · Groq API (LLM)

## Business problem
A retail company has seen purchasing patterns shift across demographics, categories and channels, and wants to know what drives spending and repeat purchases. The question ([full brief](Business%20Problem%20%20Document.pdf)):

> *How can the company leverage consumer shopping data to identify trends, improve customer engagement, and optimize marketing and product strategies?*

## Key findings
- **Frequent buyers drive the year.** Projected annual revenue is **$4.07M** (95% CI $3.93M–$4.22M), and the top 20% of customers bring in **56.6%** of it.
- **Discounts don't lift spend.** 43% of orders are discounted, yet average spend is the same with and without one ($59.28 vs $60.13, p = 0.27). Subscriptions show the same pattern.
- **Best-sellers have weak ratings.** 6 of the 10 highest-revenue products are among the 10 lowest-rated.
- **Clothing and Accessories bring in 76% of revenue** through order volume, not price: average order value is $57–$60 in every category.
- **Next step:** test a minimum-spend offer for Loyal Bargain Shoppers (226 customers per group, 3 weeks), and launch only if it adds at least $5 per order.

## Customer personas (RFM + K-means, k = 4)
| Persona | Customers | Avg order | Purchases / year | Share of annual revenue | Strategy |
|---|---|---|---|---|---|
| Rising Regulars | 26% | $61 | 30 | 44.7% | Convert to loyalists: subscription onboarding, milestone rewards |
| High-Value Loyalists | 24% | $82 | 18 | 33.4% | VIP perks instead of blanket discounts |
| Loyal Bargain Shoppers | 24% | $37 | 20 | 17.9% | Minimum-spend offers and bundles to grow basket size |
| Occasional Shoppers | 26% | $59 | 3 | 4.0% | Win-back reminders before peak seasons |

## GenAI insight layer
An LLM writes the executive summary and campaign drafts, but Python computes every number, and a checker verifies each figure in the text against the data. Grounding the prompt in the computed facts raised verified figures from **84.9% to 99.0%**.

## Repository
| File | What it is |
|---|---|
| `Customer_Shopping_Behavior_Analysis.ipynb` | Main notebook: cleaning, EDA, segmentation, projection, A/B design, PostgreSQL load, GenAI |
| `customer_behavior_sql_queries.sql` | 23 PostgreSQL queries: business questions, RFM and persona KPIs, A/B test support |
| `customer_behavior_analysis.xlsx` | Formula-driven workbook: persona KPIs, scenarios, customer lookup, power calculator |
| `customer_behavior_dashboard.pbix` | Power BI dashboard · build notes in `POWER_BI_GUIDE.md` |
| `TABLEAU_GUIDE.md`, `tableau_locations.csv` | Location performance check (funnel plot) in Tableau |
| `genai_layer.py`, `genai_outputs/` | LLM layer, fact-checker and saved evaluation results |
| `ab_test_plan.md` | A/B test plan for the minimum-spend offer |
| `Customer Shopping Behavior Analysis.pdf`, `.pptx` | Project report and presentation |
| `customer_shopping_behavior.csv`, `customer_segments.csv`, `persona_strategy.csv` | Raw data, segmented output, persona strategies |

## How to run
```bash
pip install -r requirements.txt
jupyter notebook Customer_Shopping_Behavior_Analysis.ipynb
```
- **PostgreSQL (Section 7):** set the `PG_PASSWORD` environment variable; `PG_USER` defaults to `postgres`.
- **GenAI (Section 8):** loads the saved results by default. To call the model again, set `GROQ_API_KEY` (free key at console.groq.com).

**Data:** [Customer Shopping Trends Dataset](https://www.kaggle.com/datasets/iamsouravbanerjee/customer-shopping-trends-dataset) (Kaggle), a public synthetic dataset with one row per customer and no transaction dates, so annual figures are projections from each customer's stated purchase frequency.
