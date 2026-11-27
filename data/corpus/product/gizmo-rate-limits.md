# Gizmo API Rate Limits

The Gizmo API allows 1,000 requests per minute on the free tier and 10,000 requests per minute on the Pro tier. Limits are applied per API key.

If you exceed the limit, the API returns HTTP 429 with a Retry-After header that says how many seconds to wait. The default SDK client retries 3 times with exponential backoff before raising a RateLimitError.

Customers that need higher limits can request a quota increase through their account manager; increases are reviewed within 5 business days.
