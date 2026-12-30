#!/usr/bin/env bash
# Merge a pull request of this repository, only if its branch contains the
# present main and its checks passed at that very commit (AGENTS.md, "How much
# to run"). GitHub merges a stale branch without a word when no line conflicts,
# and a check from before main moved says nothing about the two together.
#
#     tools/merge_pr.sh NUMBER
#
# Needs gh and jq. For maintainers; it changes nothing but the pull request.
set -euo pipefail

number=${1:?usage: tools/merge_pr.sh NUMBER}
repo=$(gh repo view --json nameWithOwner --jq .nameWithOwner)
IFS=$'\t' read -r state base head branch < <(gh pr view "$number" -R "$repo" \
    --json state,baseRefName,headRefOid,headRefName --jq '[.state, .baseRefName, .headRefOid, .headRefName] | @tsv')
[ "$state" = OPEN ] || { echo "#$number is $state"; exit 1; }
[ "$base" = main ] || { echo "#$number goes into $base, not main"; exit 1; }

behind=$(gh api "repos/$repo/compare/$base...$head" --jq .behind_by)
if [ "$behind" != 0 ]; then
    echo "#$number: $branch lacks $behind commits of $base. These came in since:"
    git fetch -q origin "$base" "pull/$number/head"
    git log --merges --first-parent --format='  %s: %b' "$head..origin/$base" | grep -v '^ *$' | cut -c1-160 || true
    echo "Read them for a newer form of anything the branch uses. Rebase onto $base or"
    echo "merge it in, run what AGENTS.md, \"How much to run\", item 6 names, and push."
    exit 1
fi
# The checks of this commit: each is there, and every run of it has passed.
checks=$(gh api "repos/$repo/commits/$head/check-runs?per_page=100" \
    --jq '[.check_runs[] | {name, result: (.conclusion // .status)}]')
for need in lint cpu; do
    result=$(jq -r --arg n "$need" \
        '[.[] | select(.name == $n) | .result] | if . == [] then "missing" else unique | join(", ") end' <<<"$checks")
    [ "$result" = success ] || { echo "#$number: check $need at ${head:0:7} is $result"; exit 1; }
done
# Not required: a change of GitHub's Windows runner would hold every merge.
windows=$(jq -r '[.[] | select(.name == "cpu-windows") | .result] | if . == [] then "missing" else unique | join(", ") end' <<<"$checks")
[ "$windows" = success ] || echo "Warning: #$number: check cpu-windows at ${head:0:7} is $windows" >&2
gh pr merge "$number" -R "$repo" --merge --match-head-commit "$head"
echo "#$number merged at ${head:0:7}"
