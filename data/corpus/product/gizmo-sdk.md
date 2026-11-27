# Gizmo SDK for Python

The Gizmo SDK for Python is published on PyPI as acme-gizmo and supports Python 3.9 through 3.12. Install it with pip install acme-gizmo.

Initialize the client with gizmo = Gizmo(api_key="...", region="us-east-1"). Batch requests of up to 100 items can be sent with gizmo.batch([...]).

The SDK reads the API key from the GIZMO_API_KEY environment variable if it is not passed explicitly. Never commit API keys to source control.
