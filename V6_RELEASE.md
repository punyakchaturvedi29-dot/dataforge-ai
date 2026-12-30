# DataForge AI V6 portfolio demo

`DataForge-AI-v6-demo.zip` contains the supplied V6 source and a small, deployment-only public demo guard. The existing V5 main branch is untouched. The Dockerfile rebuilds the V6 frontend and starts the real FastAPI analytics backend.

This intentionally accepts only the bundled synthetic retail dataset on the public server. Private uploads and legacy APIs are blocked, sample creation and API calls are rate-limited, workspaces expire, and the free-tier service is temporary. External AI calls are off. For authorized private data, run the full V6 app locally or use authenticated hosting with durable storage. This is a portfolio preview, not a production data-processing service.

Local smoke test: public config/health, creation of sample workspace, overview, blocked upload and session isolation passed on Python 3.12. Hosted behavior must be verified after deployment.
