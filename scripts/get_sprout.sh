#!/usr/bin/env bash
# Fetch the Fauna Sprout model from Fauna's open-source fauna-lab repository (robot assets under
# CC BY 4.0) and prepare it for scripts/setup_robot.sh. robots_private/sprout/ (not in Git) gets the
# shipped model (URDF, MJCF, USD, meshes, textures) with fauna-lab's asset LICENSE and NOTICE, and
# sprout.urdf, the URDF re-rooted at the pelvis (scripts/reroot_urdf.py) with one collision shape per
# gripper link (scripts/simplify_collisions.py). Then
#   bash scripts/setup_robot.sh sprout mjcf module info retarget map data config smoke
# Needs git and git-lfs (about 16 MB of meshes). FAUNA_LAB / SPROUT_DIR override the two folders.
set -euo pipefail
R=$(cd "$(dirname "$0")/.." && pwd)
COMMIT=6311241887215d7d7588193791928655a777e5ce   # fauna-lab main, 2026-12-10
src=${FAUNA_LAB:-$R/ext/fauna-lab}
dst=${SPROUT_DIR:-$R/robots_private/sprout}

if [ ! -d "$src/.git" ]; then
  git init -q "$src"
  git -C "$src" remote add origin https://github.com/Fauna-Robotics/fauna-lab
fi
GIT_LFS_SKIP_SMUDGE=1 git -C "$src" fetch -q --depth 1 origin "$COMMIT"
GIT_LFS_SKIP_SMUDGE=1 git -C "$src" checkout -q "$COMMIT"
git -C "$src" lfs pull --include="assets/robots/sprout/**"

mkdir -p "$dst"
cp -r "$src/assets/robots/sprout/." "$dst/"
cp "$src/assets/LICENSE" "$dst/LICENSE_fauna_assets"
cp "$src/assets/robots/NOTICE" "$dst/NOTICE_fauna"
echo "fauna-lab $COMMIT 2026-12-10" > "$dst/SOURCE"
source "$R/install/env.sh" >/dev/null
python "$R/scripts/reroot_urdf.py" "$dst/robot.urdf" pelvis_link "$dst/sprout.urdf"
python "$R/scripts/simplify_collisions.py" "$dst/sprout.urdf" "$dst/sprout.urdf"
echo "Sprout model in $dst (attribution: Sprout robot model, Copyright Amazon.com, Inc. or its" \
     "affiliates, CC BY 4.0)"
