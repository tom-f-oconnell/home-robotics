# Brings the newest code, or the commit in HOMEBOT_COMMIT, and the packages it asks for. Then the helper, with whatever options were given.
cd /code || exit 1
if [ -n "$HOMEBOT_COMMIT" ]; then
    git fetch -q --depth 1 origin "$HOMEBOT_COMMIT" && git checkout -q "$HOMEBOT_COMMIT" || { echo "Commit $HOMEBOT_COMMIT isn't to be had" >&2; exit 1; }
else
    git pull -q --ff-only --depth 1 || echo "Couldn't look for newer code. Going on with what is here" >&2
fi
pip install -q --disable-pip-version-check --only-binary=:all: -r robot/compute/requirements-pi.txt || echo "Couldn't update the packages" >&2
echo "Code: $(git rev-parse --short HEAD)"
exec python robot/compute/helper.py "$@"
