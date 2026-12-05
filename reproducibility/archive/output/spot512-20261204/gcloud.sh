#!/bin/sh
export CLOUDSDK_PYTHON=/opt/homebrew/Cellar/python@3.11/3.11.16/bin/python3.11
exec /private/tmp/cs329h-cloud-cli/google-cloud-sdk/bin/gcloud "$@"
