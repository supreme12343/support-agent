# 12-support-agent

Support ticket agent in std-only Rust. **Honest scope:** no LLM and it
**sends nothing** — deterministic classification plus a small built-in
knowledge base, drafting responses for a human to review. Offline, no
external crates.

## What it does
- Parses ticket blocks separated by `---`, with `Ticket:` / `Customer:` /
  `Subject:` headers, a blank line, then the body.
- **Issue classification:** billing, login/access, bug, feature request,
  shipping, account, other (keyword-hit voting).
- **Sentiment:** positive/negative lexicon score (with `!!!` as a mild
  negative signal).
- **Urgency:** weighted signals ("locked out", "charged twice", "data loss",
  "deadline", repeat contact, negative sentiment…) → low/medium/high/critical,
  with reasons printed.
- **KB lookup:** 6 built-in articles (password reset, payment, crashes,
  delivery tracking, account changes, feature requests) ranked by keyword
  overlap.
- **Escalation decision:** escalate on critical urgency, very negative
  sentiment, billing/security risk, high urgency + negative sentiment, or
  **no KB match** (low confidence) — feature requests are exempt.
- **Draft response:** personalised greeting, apology when sentiment is
  negative, best KB answer with its article ID, escalation note when
  escalated. Tickets are printed most-urgent first.

## Run
```bash
cargo run                  # built-in 5-ticket sample queue
cargo run -- tickets.txt   # your own file in the same block format
cargo test
```

Demo output (abridged):
```
T-1002 [billing] urgency=critical sentiment=negative(-7) escalate=YES
   KB: KB-102 Updating payment method / failed payment (4 keyword hits)
   Escalation: critical urgency
   Draft response (human review required):
     Hi Jordan, I'm really sorry for the trouble ...
Summary: 3/5 escalated; issue types seen: billing, feature request, login/access, other, shipping
```

## License

AGPL-3.0-only. See [../LICENSE](../LICENSE).

## UI

Agent Console (Raylight design, same for all 20 tools): `cargo run --bin ui -- 7878`, then open http://127.0.0.1:7878 — see [UI.md](UI.md).
