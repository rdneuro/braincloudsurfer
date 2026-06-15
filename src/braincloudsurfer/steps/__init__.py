"""Pipeline step modules for BrainCloudSurfer.

Each step is a standalone module with a `run()` function that takes
a subject record dict and a BCSConfig, returns an updated subject record
with paths to produced outputs, and manages its own VRAM/RAM cleanup.
"""
