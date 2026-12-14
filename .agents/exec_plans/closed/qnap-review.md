# QNAP review deployment

Keep the gallery, accounts and approval actions. Add TOML deployment settings, mount verification and NAS move recovery, reviewer station leases, and a local MCP audit service with a resumable worker. No production NAS address, mount, or model runtime was provided. Verify on scratch data and exercise the model interface with a stub.

Preflight confirmed Python 3.11, Pillow, SQLite, NumPy and Node. The optional MCP SDK requires a separate install for protocol verification.

Implemented the TOML deployment configuration, mount verification and NAS move fingerprints, optional reviewer leases, and the MCP stdio server with a durable worker and admin flag import. Account migration retains history. The app supports loopback, a configured HTTPS proxy origin, and direct TLS.

Verified lease conflict, switching, expiry and release, protected previews, HTTP host and origin checks, secure cookies, the actual direct TLS CLI listener, MCP tool negotiation and job submission, the worker against a localhost vision stub, admin import and approval and undo, simulated mount failure recovery, and local state migration. Production QNAP link and move support and model accuracy and throughput remain deployment checks.
