#!/usr/bin/env bash
# ALFRED json_2.1.0 (36 MB; trajectories, PDDL plans, expert actions, annotations) -> Drive archive.
set -e
source /content/repo/colab/vars.sh
D=$HVLA_PROJECT/archive/alfred; mkdir -p $D
curl -sL --retry 10 -C - -o /content/json_2.1.0.7z https://ai2-vision-alfred.s3-us-west-2.amazonaws.com/json_2.1.0.7z
7z x -y -o/content/alfred_json /content/json_2.1.0.7z >/dev/null
rsync -a /content/alfred_json/json_2.1.0 $D/ && rm -rf /content/alfred_json /content/json_2.1.0.7z
for s in train valid_seen valid_unseen; do echo "$s: $(ls $D/json_2.1.0/$s | wc -l) task dirs"; done
