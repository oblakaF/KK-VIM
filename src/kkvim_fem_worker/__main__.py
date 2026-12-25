"""``python -m kkvim_fem_worker``: one JSON request on stdin, one JSON answer on stdout; with arguments, the CLI."""

import sys

from kkvim_fem_worker import main

sys.exit(main())
