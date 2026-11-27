# Widget Pro Integrations

Widget Pro integrates with Snowflake, BigQuery, PostgreSQL and Amazon S3 as data sources, and with Slack and Microsoft Teams for alerts.

The Snowflake connector syncs every hour on the Team plan and every 15 minutes on the Enterprise plan. Integrations can be configured only by Admins and Owners.

Outbound webhooks are signed with an HMAC-SHA256 signature in the X-Acme-Signature header and are retried up to 5 times with exponential backoff if the receiving endpoint fails.
