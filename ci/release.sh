#!/bin/sh
# Run from a model project with a clean output directory.
set -eu
: "${AXICON_IMAGE:?Set AXICON_IMAGE to a versioned OCI reference}"
axicon validate --request request*.json --strict-fetch --report fetch.json
axicon optimize tune.npz holdout.npz
axicon --config release/axicon.yaml benchmark > pipeline.json
axicon --config release/axicon.yaml package "$@"
axicon --config release/axicon.yaml deploy --image "$AXICON_IMAGE" --secret "${AXICON_SECRET:-axicon-runtime}" > openshift.yaml
printf '%s\n' "Ready for image build: image/  |  Review: release/trials.json pipeline.json openshift.yaml"
