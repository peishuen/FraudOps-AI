# POL-10: Online Card Testing and Rapid Escalation

- **Policy ID:** POL-10
- **Trigger Conditions:** Two or more online transactions (categories ending in `_net`) occur within 1 hour where a small test charge (under $25) is followed by a large purchase (above $300).
- **Required Action:** BLOCK_AND_ESCALATE immediately and flag for card replacement.
- **Notes:** Fraudsters frequently test stolen card details with a small online purchase before attempting a high-value checkout.
