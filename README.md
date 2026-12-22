# Pre-Delinquency Risk Engine

A FastAPI service that scores how likely a bank customer is to miss a payment in the next 30 days, from six spending and cash-flow signals.

**Result:** ROC-AUC 0.89 and 93% accuracy on 1,600 held-out customers. **The data is synthetic**, so this shows a working pipeline, not real-world performance.

| Model | ROC-AUC | Accuracy | Precision | Recall |
|---|---|---|---|---|
| Always predict "no default" | 0.50 | 80% | - | 0% |
| Logistic regression | 0.896 | 94% | 0.95 | 0.74 |
| XGBoost (served by the API) | 0.890 | 93% | 0.91 | 0.73 |

Precision and recall are for the "will default" class. About 20% of customers are in it.

**What I learned:** logistic regression matches XGBoost here. The synthetic labels come from a weighted sum of the features plus 5% random label flips, so there is no non-linear pattern for XGBoost to find.

## How it works

1. `ml/data/generate_synthetic_data.py` creates 8,000 customers.
2. `ml/training/train_model.py` scales the features, trains XGBoost and saves the model.
3. `backend/app.py` loads the saved model and serves `POST /predict`.

**Features:** salary delay, savings drop, gambling spend increase, utility payment delay, ATM withdrawal increase, failed auto-debits.

## Run it

```bash
git clone https://github.com/IshaanMogs/pre-delinquency-engine.git
cd pre-delinquency-engine
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python ml/training/train_model.py
uvicorn backend.app:app --reload
```

Open http://127.0.0.1:8000/docs and try `POST /predict`:

```json
{
  "salary_delay_days": 8,
  "savings_balance_drop_pct": 30,
  "gambling_spend_increase_pct": 20,
  "utility_payment_delay_days": 5,
  "atm_withdrawal_increase_pct": 15,
  "failed_autodebit_count": 3
}
```

The response has a `risk_probability` (above 0.99 for this customer) and a `risk_label` of 1.

## Limitations and next steps

- Test on a real public credit dataset.
- Tune the 0.5 threshold. The model currently misses about 27% of defaulters.
- Add an explanation for each prediction (SHAP).

The PRD, tech stack and `todo.md` files describe a larger planned system. Only the parts listed above are built.
