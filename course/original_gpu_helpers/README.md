# Original GPU inference helpers

These five files are byte-for-byte copies of inference helpers in the original course submission. Kaining Tian's ownership of work outside fine-tuning is user-confirmed. `../source_manifest.json` records each original hash.

They require CUDA and the appropriate local SentenceTransformer or sentiment checkpoint. The local reproducibility work uses a CPU encoder; these helper files were not executed on CUDA in that environment. The original teammate fine-tuning entry point is not included. The files retain their course import layout; run their entry points from this folder or add this folder to the Python module path in an isolated GPU environment.
