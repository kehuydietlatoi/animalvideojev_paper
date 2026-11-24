#!/bin/bash
# Stop the stream once 70 GB have been passed to tar (user: "download only about 70gb").
cd "$(dirname "$0")"
until grep -q "^.* 70 / 391 GB" fetch.log; do sleep 10; done
sleep 15                                   # let tar consume the last chunk
pkill -f "[f]etch_test_videos.sh"; pkill -f "[c]url -sf -r .*full_video"; pkill -f "[t]ar -xz -T test_members"
echo "$(date +%T) stopped at 70 GB by user request; extracted $(ls full_videos | wc -l)" >> fetch.log
touch FETCH_STOPPED_70GB
