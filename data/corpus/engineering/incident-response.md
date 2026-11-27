# Production Incident Response

Severity levels: SEV1 is a customer-facing outage and PagerDuty pages the on-call engineer immediately. SEV2 is a major feature degraded for more than 10% of users. SEV3 is a minor issue with a workaround. SEV4 is cosmetic.

For any SEV1 or SEV2, the on-call engineer becomes incident commander, opens a Zoom bridge immediately and posts updates in the #incident Slack channel every 30 minutes.

Customer-facing status updates are written by the on-call support lead and approved by an Engineering Director before being posted on the status page.

A written root-cause analysis (postmortem) is required for every SEV1 and SEV2 within 5 business days of resolution. SEV3 and SEV4 issues are tracked as normal tickets without a postmortem.
