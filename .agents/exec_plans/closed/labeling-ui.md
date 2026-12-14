# Labeling interface

Implement issue #8 on the existing labeling UI branch. Keep the review gallery available at its current route. Add a Turkish labeling page, admin views, a proposed interface contract for #7, and basic tests. Use Node and the existing Python/Pillow environment for validation. Issue #7 is an external integration dependency.

Implemented the separate labeling route, reviewer picker and resume flow, Turkish stage controls and guide, and admin user/count/CSV views. The frontend contract is in dataset_review/labeling-api.md. Verified validation, save/advance and preview behavior with Node tests and checked static routes with the Python HTTP handler. Live API integration depends on #7. Verified example images and phase-two charts and consensus remain follow-up work.
