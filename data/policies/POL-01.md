# POL-01: High-Value Spending Anomaly

- **Policy ID:** POL-01
- **Trigger Conditions:** Transaction amount is at least 5 times higher than the cardholder historical average spend, OR single transaction exceeds $1,000 with an ML risk score above 0.70.
- **Required Action:** ESCALATE for analyst review, or BLOCK_AND_ESCALATE if combined with another policy violation.
- **Notes:** Always compare the current transaction amount against the cardholder normal spending range before deciding.
