#!/bin/sh
# Copyright 2026 DLYog Lab Research Services LLC
# SPDX-License-Identifier: Apache-2.0
# Run af straight from a clone, without installing (needs python3 3.9+).
# Installed users run `af` instead: pip install autonomousfrontier  (or: pipx install .)
here="$(cd "$(dirname "$0")" && pwd -P)"
AF_PROG="$0" PYTHONPATH="$here${PYTHONPATH:+:$PYTHONPATH}" exec python3 -m autonomousfrontier "$@"
