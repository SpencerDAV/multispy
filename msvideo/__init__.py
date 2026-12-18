"""Video front end for MultiSpy.

Turns handheld video into an ordinary ``project.multispy``: keyframes chosen,
control lines detected and labelled, tie points tracked. The solver is not
touched -- everything this package produces is evidence a person could have
clicked.

Deliberately a separate package with its own requirements (OpenCV). ``multispy``
never imports it, so the core stays numpy/scipy/pillow and the Pyodide static
build is unaffected. Design: ``docs/multispy-video-frontend.md`` in the
Animation Studio folder (kept out of this public repository).
"""
