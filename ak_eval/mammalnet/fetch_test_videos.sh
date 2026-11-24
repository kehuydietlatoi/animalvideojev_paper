#!/bin/bash
# Stream MammalNet full_video.tar.gz (391,903,167,363 bytes) from S3 in 1 GB range chunks (with retries) into tar,
# extracting only the test-split videos listed in test_members.txt. Nothing else is written to disk.
cd "$(dirname "$0")"
URL=https://mammalnet.s3.amazonaws.com/full_video.tar.gz
SIZE=391903167363; CH=1000000000
chunks() {
  for ((s=0; s<SIZE; s+=CH)); do
    e=$((s+CH-1)); [ $e -ge $SIZE ] && e=$((SIZE-1))
    for try in 1 2 3 4 5 6 7 8 9 10; do
      curl -sf -r $s-$e $URL -o .chunk && [ $(stat -c %s .chunk) -eq $((e-s+1)) ] && break
      echo "$(date +%T) retry $try chunk $s" >> fetch.log; sleep 20
    done
    [ $(stat -c %s .chunk) -eq $((e-s+1)) ] || { echo "$(date +%T) FAILED chunk $s" >> fetch.log; touch FETCH_FAILED; exit 1; }
    cat .chunk
    echo "$(date +%T) $(( (e+1)/1000000000 )) / $((SIZE/1000000000)) GB  extracted $(ls full_videos 2>/dev/null | wc -l)" >> fetch.log
  done
  rm -f .chunk
}
echo "$(date +%T) start" >> fetch.log
chunks | tar -xz -T test_members.txt 2>> tar_err.log
n=$(ls full_videos | wc -l); echo "$(date +%T) done, extracted $n" >> fetch.log
[ -e FETCH_FAILED ] || touch FETCH_DONE
