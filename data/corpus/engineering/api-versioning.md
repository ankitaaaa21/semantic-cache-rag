# Public API Versioning

Acme's public REST API is versioned in the URL path, for example /v2/events. A new major version is released only for breaking changes.

When a new major version ships, the previous version is supported for 12 months. Customers are notified of deprecations by email and in the changelog at least 6 months before an endpoint is removed.

Additive changes such as new optional fields or new endpoints are not breaking and are released without a version change.
