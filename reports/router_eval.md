# Router evaluation

100 hand-labelled queries (`data/eval/router_labels.json`), plus the expected routes on the eval-set questions (`data/eval/eval_set.json`).

| Router | Accuracy | Complex recall | Simple→Complex errors | Complex→Simple errors | Avg latency |
|---|---|---|---|---|---|
| rules (query features) | 98.0% | 95.2% | 0 | 2 | 0.1 ms |
| rules on eval-set questions (60) | 91.7% | 85.0% | 2 | 3 | 0.1 ms |
| rules (+ retrieval features) | 98.0% | 95.2% | 0 | 2 | 15.0 ms |
| LLM (ollama_chat/qwen2.5:1.5b) | 87.0% | 90.5% | 9 | 4 | 1616.4 ms |

Misclassified by rules (query features):
- (complex→simple) How should a new remote hire in Germany get their laptop, equipment and VPN access set up?
- (complex→simple) How does Acme's API versioning policy protect customers from breaking changes?

Misclassified by rules on eval-set questions (60):
- (simple→complex) How do I reset my Widget Pro password if my company uses SSO with Okta?
- (simple→complex) What happens if I exceed the Gizmo API rate limit?
- (complex→simple) How does the canary deployment work and when is a rollback triggered?
- (complex→simple) How do approval requirements change as purchase amounts increase?
- (complex→simple) What is the process and timeline for onboarding a new vendor that will handle customer PII?

Misclassified by rules (+ retrieval features):
- (complex→simple) How should a new remote hire in Germany get their laptop, equipment and VPN access set up?
- (complex→simple) How does Acme's API versioning policy protect customers from breaking changes?

Misclassified by LLM (ollama_chat/qwen2.5:1.5b):
- (simple→complex) How many paid sick days do hourly employees get?
- (simple→complex) When is a doctor's note required for sick leave?
- (simple→complex) How long can I work from another country?
- (simple→complex) How long can privileged access be granted for?
- (simple→complex) Within how many hours must GDPR breaches be reported?
- (simple→complex) How many changed lines should trigger splitting a PR?
- (simple→complex) When is the deployment freeze?
- (simple→complex) What does the Snowflake connector sync interval on Team?
- (simple→complex) Which header contains the webhook signature?
- (complex→simple) If an hourly employee works on Christmas Day, how are they paid and do they need approval?
- (complex→simple) If a vendor only needs INTERNAL data, how does its review differ from one handling contracts?
- (complex→simple) What would happen if I split a $60,000 software purchase into two orders?
- (complex→simple) If our uptime was 99.5% and maintenance was announced 48 hours ahead, are we owed a credit?
