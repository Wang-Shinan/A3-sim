# Third-party sources

- `vendor/reki`: Kyutai REKI, MIT and Apache-2.0 notices retained, pinned commit in `manifests/sources.json`.
- `vendor/a3`: Eter0109 A3 dual-arm simulator, MIT notice retained; bundled robot/mesh asset notices remain in place.
- Public base weights: `kyutai/reki-2b-libero`, model card declares CC BY-NC-SA 4.0. Model weights are distributed as separate artifacts, not relicensed by this repository.
- Dataset: `Eter0109/a3-front-close-left-100`, fixed revision and file hashes in `manifests/artifacts.json`.
- Processor/config: `Qwen/Qwen3.5-2B`, fixed revision in the same manifest; no redundant Qwen model-weight download.

Team-owned integration code is separate from these upstream works. Copyright/license notices in vendored files are intentionally preserved.
