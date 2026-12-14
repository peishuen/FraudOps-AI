# POL-07: Low-Risk False Positive Approval

- **Policy ID:** POL-07
- **Trigger Conditions:** ML fraud probability is below 0.35, spending matches user history (under 2x average), and no other fraud policies are triggered.
- **Required Action:** APPROVE transaction and close the alert as a false positive.
- **Notes:** Avoid unnecessary card blocks when customer history looks normal.
